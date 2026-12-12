# The core regression set: shortened versions of the examples, coarse meshes and
# tens of steps, captured by capture.jl and checked after every commit by
# compare.jl.
#
#   C1   blast_2D, serial and threaded: CartesianGrid 2D, MUSCLHancock, Roe,
#        Venkatakrishnan, SlipWall; threaded equals serial bit for bit
#   C2   shock_tube_2D: Inlet, Outlet, Zerograd, periodic, a 1D limiter,
#        EulerExplicit, MUSCLMidpoint
#   C3   channel_unstructured_2D: UnstructGrid, Pressure, TotalPressure, AUSM
#   C4   shock_tube_1D: 1D, the explicit schemes, Richtmyer included
#   C5   detonation_1D: reacting Euler, the source term, constrainU!
#   C6   rotating_detonation_2D: periodic reacting flow in 2D. Both keep Roe's flux, under
#        which the composition reaches the clamp, where the examples run SLAU2
#   C7   shock_tube_3D on LoopbackComm: 3D, a Cartesian decomposition, AUSM, Lax;
#        the AUSM run equals its serial twin
#   C8   blast_octree_2D: a statically refined octree
#   C9   cylinder_shock_walls_2D, coarsest level, all three walls: cut cells,
#        a blocked grid, GhostCellWall; mass balance and drag
#   C10  blast_regrid_2D, shortened: regrid, limited-linear prolongation, 2:1
#        balance; no output hook and whole steps, so that C15 can equal it
#   C11  wedge_cut_2D, shortened: a regrid with an embedded body
#   C12  the decomposed regrid of blast_regrid_2D on LoopbackComm: regrid and
#        repartition; equals serial
#   C13  heat_gaussian_2D and heat_pipe_cut_2D: explicit and implicit diffusion, BiCGStab,
#        DirectLU, DeferredCorrection, the corrected face gradient on cut cells
#   C14  C1, C8, C9 (cut) and C13 under CheckedExec and MirrorExec: every loop
#        body admissible and nothing left on the host, without a device
#   C15  C10 stopped halfway, written, read back and continued: restart,
#        startStep and the regrid cadence; equals the uninterrupted C10
#   C16  C1, C9 (cut) and C13 with a Float32 state: each within SINGLE_PRECISION
#        of its Float64 twin, and C1 under CheckedExec widening no float
#   C17  lid_cavity_2D, shortened: incompressible flow under PISO on the box and a
#        refined tree, linear upwind, the non-orthogonal correctors
#   C18  a Mach 6 bow shock forming on a cut cylinder: AUSM+, SLAU2, HLLC,
#        HLLC-LM, Rusanov's and the central-upwind flux; SLAU2 threaded and on
#        three ranks, HLLC-LM threaded and the central-upwind flux on three
#        ranks, each equal to its serial run
#   C19  meshes OpenFOAM made: a blast in polyhedra, a pulse across polyhedra
#        cyclic on every side, threaded and on OpenFOAM's four ranks equal to
#        its serial run, and PISO on them in 3D
#   C20  nozzle_1D: a duct, Anderson's nozzle from a reservoir to an Outlet
#        under FaceBoundary and CellBoundary, on three ranks equal to its
#        serial run, and a cylindrical blast in a duct closed at its axis
#   C21  meshes of blocks: forward_step_2D's three under AUSM+, and
#        cylinder_incompressible_2D's twelve and backward_step_2D's two under
#        PISO, so the mesher's numbering is held
#   C22  taylor_green_3D: the finite-difference space with its transport
#        terms at order 6 on a periodic box, threaded equal to its serial run
#   C23  flame_turbulence_2D: a one-step flame at order 6 between the
#        non-reflecting inlet and outlet, in a tube and on a strip periodic
#        across, the strip threaded equal to its serial run
#   C24  channel_3D: the turbulent channel under PISO on a box graded to the
#        walls, driven by the uniform force, WALE's model, central convection
#        with the symmetry-preserving coupling, BDF2 and the faces' Courant
#        measure; threaded and on two ranks equal to its serial run
#   C25  taylor_green_3D with a model: the finite-difference space at order 6
#        with the dynamic Smagorinsky model; threaded and on two ranks equal
#        to its serial run
#   C26  cylinder_incompressible_2D cut short: C21's twelve blocks ending eight
#        diameters past the body at a convective outlet, its pressure free and
#        its outflow balanced, a dye from the inlet, from rest under BDF2;
#        threaded and on two ranks equal to its serial run
#   C27  a reactor box: hydrogen and air on Li et al.'s mechanism in a closed
#        box with a hot kernel, the kinetics split by Strang's splitting with
#        Rodas5P; threaded, on two ranks, under CheckedExec and continued
#        from a restart equal to its serial run, and under alpha-QSS
#   C28  premixed_flame_1D, a few steps: the stoichiometric hydrogen flame
#        with mixture-averaged transport between the non-reflecting inlet and
#        outlet, at order 6 threaded and on two ranks equal to its serial
#        run, and on the finite volumes with the Soret effect
#
# A case runs one or more problems and returns a CaseResult for each: every owned
# cell's final state under its global key, in ascending key order, with the cell
# volumes, the final time and step count, what the output hook saw, and any
# numbers the case adds. Totals are summed here, in key order, so they do not
# depend on the rank count. Covered cut-cell leaves are rows too, as they are in
# a restart file.
#
# 'sameAs' names a result this one must equal exactly (a threaded or decomposed
# run against its serial twin, a continued run against the uninterrupted one),
# 'near' one it must match to SINGLE_PRECISION (a Float32 run against its
# Float64 twin), and 'checks' are properties that must hold rather than numbers
# to compare.

struct CaseResult
  name    :: String
  keys    :: Vector{Int64}
  U       :: Matrix{Float64}
  volume  :: Vector{Float64}
  time    :: Float64
  step    :: Int64
  hooks   :: Matrix{Float64}             # one row per hook call: time, value
  numbers :: Vector{Pair{String,Float64}}
  sameAs  :: String
  near    :: String
  checks  :: Vector{Pair{String,Bool}}
end

# What a Float32 run is held to against its Float64 twin, relative to each
# column's largest value: about a hundred ulps of Float32. The numbers a case
# adds are not compared, since a total that is zero in Float64 is round-off in
# Float32.
const SINGLE_PRECISION = 1.0e-5

# ---------------------------------------------------------------- harness ---

# Owned leaves in ascending key, as the restart writer orders them.
function ownedRows(grid, U)
  cells = Oblique.restartOrder(grid)
  Uh    = Array(U)
  return ([Oblique.domainCellId(grid, c) for c in cells], Uh[cells, :],
          [Oblique.cellVolume(grid, c) for c in cells])
end

# The rows of every rank, merged into one ascending key order.
function mergeRows(parts)
  keys = reduce(vcat, [p[1] for p in parts])
  U    = reduce(vcat, [p[2] for p in parts])
  vol  = reduce(vcat, [p[3] for p in parts])
  perm = sortperm(keys)
  all(>(0), diff(keys[perm])) || error("two ranks own the same cell")
  return keys[perm], U[perm, :], vol[perm]
end

function totals(U, vol)
  t = zeros(size(U, 2))
  for k = 1:size(U, 2), i = 1:size(U, 1)
    t[k] += U[i, k] * vol[i]
  end
  return ["total.$k" => t[k] for k = 1:size(U, 2)]
end

function makeResult(name, rows, t, step; hooks = zeros(0, 2),
                    numbers = Pair{String,Float64}[], sameAs = "", near = "",
                    checks = Pair{String,Bool}[])
  keys, U, vol = rows
  return CaseResult(name, keys, U, vol, t, step, hooks,
                    vcat(totals(U, vol), numbers), sameAs, near, checks)
end

# An output hook that records its time and one reduced value, on rank 0. It is
# there for the output clock and the state refresh before a hook, which a new
# time loop has to reproduce, and in a regrid case for the refresh it gives the
# regrid criterion when both fall on one step. A callback keeps its own clock,
# so each rank's run is given its own; the ranks share the log.
function hookRecorder(value, interval)
  log = Tuple{Float64,Float64}[]
  record = function (integ, n)
    v = value(integ)                           # a collective: every rank calls it
    Oblique.myRank(integ.grid) == 0 && push!(log, (integ.t, v))
    return
  end
  return () -> Oblique.Callback(Oblique.EveryTime(interval), record), log
end

hookMatrix(log) = isempty(log) ? zeros(0, 2) : [first.(log) last.(log)]

maxPressure(integ) = Oblique.reduceMax(integ.grid, integ.V, Oblique.layout(integ.physics).iP)
maxFirst(integ)    = Oblique.reduceMax(integ.grid, integ.U, 1)

# A run of 'problem' on 'grid', its conditions attached, with the output hook,
# the regrid and the restart asked for, in that order. The caller sets and syncs
# the state.
function caseRun(problem, scheme, grid, control; ws, exec = Oblique.SerialExec(),
                 hook = nothing, adapt = nothing, restartDir = nothing)
  callbacks = hook === nothing ? () : (hook(),)
  adapt      === nothing || (callbacks = (callbacks..., Oblique.Regrid(adapt)))
  restartDir === nothing || (callbacks = (callbacks..., Oblique.Restart(restartDir)))
  return Oblique.init(problem, scheme, grid; ws = ws, control = control, exec = exec,
                  callbacks = callbacks)
end

# Every rank of a loopback world solved at once; the ranks must end together.
function solveRanks!(integs, world, tEnd)
  times = zeros(length(integs))
  Oblique.lockstep(world) do r
    times[r] = Oblique.solve!(integs[r], tEnd)
  end
  all(==(times[1]), times) || error("the ranks ended at different times")
  return times[1]
end

# The backends a case can run on. A run binds its backend to its grid, the
# conditions already attached.
serialExec()   = Oblique.SerialExec()
threadedExec() = Oblique.ThreadedExec()
checkedExec()  = Oblique.CheckedExec()
mirrorExec()   = Oblique.MirrorExec()

arena(n, ex, ::Type{T} = Float64) where {T} =
  ex isa Oblique.MirrorExec ? Oblique.Workspace(Oblique.mirrorArena(n)) : Oblique.Workspace(zeros(T, n))

function backendChecks(ex)
  if ex isa Oblique.CheckedExec
    rep = ex.report
    return ["loop bodies were inspected" => Oblique.nKernels(rep) > 0,
            "no capture a device cannot hold" => isempty(rep.captures),
            "no dynamic dispatch" => isempty(rep.dispatch),
            "no computed Symbol or String" => isempty(rep.values),
            "no float widened" => isempty(rep.widened),
            "no allocating loop body" => isempty(Oblique.allocatingKernels(rep))]
  elseif ex isa Oblique.MirrorExec
    return ["loop bodies were inspected" => !isempty(ex.report.seen),
            "nothing left on the host" => isempty(Oblique.onHost(ex.report))]
  end
  return Pair{String,Bool}[]
end

const IDEAL = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

# A finite-volume Euler problem on the ideal gas.
idealProblem(D, flux, reconstruction, gradient = Oblique.LeastSquares(Oblique.WideNeighbours());
             boundary = Oblique.FaceBoundary()) =
  Oblique.Problem(Oblique.Euler(dim = D, thermo = IDEAL),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, gradient = gradient, boundary = boundary))

function idealState!(U, physics, c, rho, vel, P)
  th, L = physics.thermo, Oblique.layout(physics)
  U[c, L.irho] = rho
  ke = 0.0
  for d = 1:length(vel)
    U[c, L.irhou[d]] = rho * vel[d]
    ke += vel[d]^2
  end
  U[c, L.irhoEt] = rho * (th.Cv * P / (rho * th.R) + 0.5 * ke)
  return
end

function reactingState!(U, physics, c, rho, vel, T, Y)
  th, L = physics.thermo, Oblique.layout(physics)
  U[c, L.irho] = rho
  ke = 0.0
  for d = 1:length(vel)
    U[c, L.irhou[d]] = rho * vel[d]
    ke += vel[d]^2
  end
  U[c, L.irhoEt]   = rho * (Oblique.internalEnergy(th; T = T, Y = [Y]) + 0.5 * ke)
  U[c, L.irhoY[1]] = rho * Y
  return
end

wallsAll!(grid) = foreach(g -> Oblique.setBC!(grid, g, Oblique.SlipWall()), keys(grid.boundaryGroup))

# ------------------------------------------------------------------ C1 ------
# blast_2D: a CartesianGrid, MUSCLHancock, Roe, Venkatakrishnan and walls.

function blastCartesian(name, execFor; n = 24, tEnd = 3.0e-4, sameAs = "", near = "",
                        T::Type{F} = Float64) where {F}
  grid = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0])
  wallsAll!(grid)
  ex      = execFor()
  problem = idealProblem(2, Oblique.RoeFlux(), Oblique.Venkatakrishnan(0.3))
  hook, log = hookRecorder(maxPressure, tEnd / 5)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.3);
                  ws = arena(65 * max(grid.nCells, grid.nFaces), ex, T), exec = ex, hook = hook)
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)
    inside = (p[1] - 0.5)^2 + (p[2] - 0.5)^2 <= 0.15^2
    idealState!(integ.U, problem.physics, c, inside ? 1.0 : 0.125, (0.0, 0.0),
                inside ? 1.0e6 : 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                    sameAs = sameAs, near = near, checks = backendChecks(ex))
end

caseC1() = [blastCartesian("C1", serialExec),
            blastCartesian("C1-threaded", threadedExec; sameAs = "C1")]

# ------------------------------------------------------------------ C2 ------
# shock_tube_2D: Inlet, Outlet, Zerograd and periodic walls, a 1D limiter,
# EulerExplicit and MUSCLMidpoint.

function tube2D(name, scheme, right; tEnd = 6.0e-4)
  grid = Oblique.CartesianGrid([40, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (false, true))
  rhoL, PL = 1.225 * 5.0, 1.0e6
  rhoR, PR = 1.225 / 2.0, 1.0e5
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = PL, density = rhoL, velocity = [0.0, 0.0]))
  Oblique.setBC!(grid, :right, right(PR))
  problem = idealProblem(2, Oblique.RoeFlux(), Oblique.VanAlbada())
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 0.2);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)
    left = p[1] <= 1.0 + 0.5 * (p[2] - 0.5)
    idealState!(integ.U, problem.physics, c, left ? rhoL : rhoR, (0.0, 0.0), left ? PL : PR)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

caseC2() = [tube2D("C2-explicit", Oblique.EulerExplicit(), P -> Oblique.Outlet(pressure = P)),
            tube2D("C2-midpoint", Oblique.MUSCLMidpoint(), P -> Oblique.Zerograd())]

# ------------------------------------------------------------------ C3 ------
# channel_unstructured_2D: an UnstructGrid nozzle, TotalPressure in, Pressure out, AUSM,
# and the multidimensional limiter an unstructured grid needs.

function nozzleVertices(nx, ny)
  vc = zeros(nx + 1, ny + 1, 2)
  for i = 1:nx+1, j = 1:ny+1
    x = -2.5 + 5.0 * (i - 1) / nx
    h = 0.5 + 0.3 * (x + 0.5)^2 / 4.0
    vc[i, j, 1] = x
    vc[i, j, 2] = h * (-0.5 + (j - 1) / ny)
  end
  return vc
end

function caseC3(; tEnd = 1.5e-3)
  grid = Oblique.UnstructGrid(nozzleVertices(30, 8))
  T0, P1 = 300.0, 1.0e5
  rho1 = P1 / (IDEAL.R * T0)
  Oblique.setBC!(grid, :left, Oblique.TotalPressure(totalPressure = 2.0e5, totalTemperature = T0,
                                            velocity = [0.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.Pressure(pressure = P1, density = rho1, velocity = [0.0, 0.0]))
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  problem = idealProblem(2, Oblique.AUSMFlux(), Oblique.BarthJespersen())
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.3);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    idealState!(integ.U, problem.physics, c, rho1, (0.0, 0.0), P1)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return [makeResult("C3", ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))]
end

# ------------------------------------------------------------------ C4 ------
# shock_tube_1D: every explicit scheme in 1D, Richtmyer included.

function tube1D(name, scheme, reconstruction, flux, bc; tEnd = 1.5e-3)
  grid = Oblique.CartesianGrid([50], [0.0], [2.0])
  Oblique.setBC!(grid, :left, bc)
  Oblique.setBC!(grid, :right, bc)
  problem = idealProblem(1, flux, reconstruction, Oblique.LeastSquares(Oblique.FaceNeighbours()))
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 0.8);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    left = Oblique.cellCentroid(grid, c)[1] <= 1.0
    idealState!(integ.U, problem.physics, c, left ? 1.225 * 5.0 : 1.225 / 2.0, (0.0,),
                left ? 1.0e6 : 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

caseC4() = [tube1D("C4-hancock",   Oblique.MUSCLHancock(),  Oblique.Ospre(),  Oblique.RoeFlux(),
                   Oblique.Zerograd()),
            tube1D("C4-midpoint",  Oblique.MUSCLMidpoint(), Oblique.Minmod(), Oblique.AUSMFlux(),
                   Oblique.Zerograd()),
            tube1D("C4-explicit",  Oblique.EulerExplicit(), Oblique.Minmod(), Oblique.LaxFlux(),
                   Oblique.SlipWall()),
            tube1D("C4-richtmyer", Oblique.Richtmyer(),     Oblique.Minmod(), Oblique.RoeFlux(),
                   Oblique.SlipWall())]

# ------------------------------------------------------------------ C5 ------
# detonation_1D: reacting Euler, the source term and constrainU!.

function reactingProblem(dim; Q = 1.5e6, A = 1.5e6, Ta = 1.0e4)
  thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = Q)
  return Oblique.Problem(Oblique.Euler(dim = dim, nScalars = 1, thermo = thermo,
                               source = Oblique.OneStepReaction(A = A, Ta = Ta)),
                     Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                                      gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
end

function detonation1D(name, scheme; tEnd = 4.0e-4)
  problem = reactingProblem(1)
  physics = problem.physics
  th      = physics.thermo
  grid = Oblique.CartesianGrid([100], [0.0], [4.0])
  Oblique.setBC!(grid, :left, Oblique.SlipWall())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 0.5);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  TR = 1.0e5 / (1.0 * th.R_u)
  for c = 1:grid.nCells
    burnt = Oblique.cellCentroid(grid, c)[1] <= 1.0
    burnt ? reactingState!(integ.U, physics, c, 3.0, (0.0,), 3500.0, 1.0) :
            reactingState!(integ.U, physics, c, 1.0, (0.0,), TR, 0.0)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

caseC5() = [detonation1D("C5-explicit", Oblique.EulerExplicit()),
            detonation1D("C5-hancock", Oblique.MUSCLHancock())]

# ------------------------------------------------------------------ C6 ------
# rotating_detonation_2D: periodic reacting flow in 2D, with an Inlet carrying Y.

function caseC6(; tEnd = 1.5e-5)
  problem = reactingProblem(2; Q = 1.4e6, A = 1.0e8, Ta = 9.0e3)
  physics = problem.physics
  R  = physics.thermo.R_u
  Lx, Ly = 0.15, 0.075
  grid = Oblique.CartesianGrid([40, 10], [0.0, 0.0], [Lx, Ly]; periodic = (true, false))
  Pf, rhof, vin = 1.0e5, 1.1, 600.0
  Oblique.setBC!(grid, :bottom, Oblique.Inlet(pressure = Pf, density = rhof, velocity = [0.0, vin],
                                      Y = [0.0]))
  Oblique.setBC!(grid, :top, Oblique.Zerograd())
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.EulerExplicit(), grid, Oblique.StepControl(cfl = 0.3);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    p   = Oblique.cellCentroid(grid, c)
    xi  = mod(p[1] / Lx, 1.0)
    eta = p[2] / Ly
    P, rho, u, v, Y = 3.0e5, 3.0e5 / (R * 1800.0), 0.0, 300.0, 1.0
    ahead = mod(xi - 0.22, 1.0)
    if 0.022 < ahead < 0.722 && eta < 0.3
      P, rho, u, v, Y = Pf, rhof, 0.0, 0.3 * vin, 0.0
    end
    if abs(mod(xi - 0.22 + 0.5, 1.0) - 0.5) < 0.022 && eta < 0.3
      P, rho, u, v, Y = 1.2e6, 1.2e6 / (R * 2800.0), 1200.0, 200.0, 0.9
    end
    reactingState!(integ.U, physics, c, rho, (u, v), P / (rho * R), Y)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return [makeResult("C6", ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))]
end

# ------------------------------------------------------------------ C7 ------
# shock_tube_3D on LoopbackComm: 3D, a Cartesian decomposition, AUSM and Lax.

tube3DProblem(flux) = idealProblem(3, flux, Oblique.VanAlbada(), Oblique.LeastSquares(Oblique.FaceNeighbours()))

function tube3DWalls!(grid)
  Oblique.setBC!(grid, :front, Oblique.Inlet(pressure = 1.0e6, density = 1.225 * 5.0,
                                     velocity = [0.0, 0.0, 0.0]))
  for s in (:back, :left, :right, :bottom, :top)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  return
end

function tube3DState!(grid, physics, U)
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)
    left = p[3] <= 1.0 + 0.15 * (p[1] - 0.2) + 0.15 * (p[2] - 0.2)
    idealState!(U, physics, c, left ? 1.225 * 5.0 : 1.225 / 2.0, (0.0, 0.0, 0.0),
                left ? 1.0e6 : 1.0e5)
  end
  return
end

const TUBE3D = (N = [6, 6, 16], x0 = [0.0, 0.0, 0.0], x1 = [0.4, 0.4, 2.0])

function tube3D(name, scheme, flux, nR; tEnd = 1.0e-3, sameAs = "")
  problem = tube3DProblem(flux)
  dec = Oblique.CartesianDecomposition(TUBE3D.N, TUBE3D.x0, TUBE3D.x1; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  foreach(tube3DWalls!, grids)
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integs = [caseRun(problem, scheme, g, Oblique.StepControl(cfl = 0.4);
                    ws = Oblique.Workspace(65 * max(g.nCells, g.nFaces)), hook = hook)
            for g in grids]
  foreach(r -> tube3DState!(grids[r], problem.physics, integs[r].U), eachindex(grids))
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
  t = solveRanks!(integs, world, tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs)
end

function tube3DSerial(name, scheme, flux; tEnd = 1.0e-3)
  problem = tube3DProblem(flux)
  grid = Oblique.CartesianGrid(TUBE3D.N, TUBE3D.x0, TUBE3D.x1)
  tube3DWalls!(grid)
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 0.4);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  tube3DState!(grid, problem.physics, integ.U)
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

caseC7() = [tube3DSerial("C7-ausm-serial", Oblique.MUSCLHancock(), Oblique.AUSMFlux()),
            tube3D("C7-ausm", Oblique.MUSCLHancock(), Oblique.AUSMFlux(), 3;
                   sameAs = "C7-ausm-serial"),
            tube3D("C7-lax", Oblique.EulerExplicit(), Oblique.LaxFlux(), 2)]

# ------------------------------------------------------------------ C8 ------
# blast_octree_2D: a statically refined octree, landing exactly on the end time.

blastOctreeProblem() = idealProblem(2, Oblique.RoeFlux(), Oblique.Venkatakrishnan(0.3))

function blastOctreeState!(integ; centre = (0.5, 0.5))
  grid = integ.grid
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)
    inside = (p[1] - centre[1])^2 + (p[2] - centre[2])^2 <= 0.15^2
    idealState!(integ.U, integ.physics, c, inside ? 1.0 : 0.125, (0.0, 0.0),
                inside ? 1.0e6 : 1.0e5)
  end
  Oblique.sync!(integ)
  return integ
end

function blastAMR(name, execFor; tEnd = 2.4e-4, sameAs = "")
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                        refine = (p, l) -> (p[1] - 0.5)^2 + (p[2] - 0.5)^2 < 0.35^2)
  wallsAll!(grid)
  ex = execFor()
  hook, log = hookRecorder(maxPressure, tEnd / 5)
  integ = caseRun(blastOctreeProblem(), Oblique.MUSCLHancock(), grid,
                  Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.LandOnEnd());
                  ws = arena(65 * max(grid.nCells, grid.nFaces), ex), exec = ex, hook = hook)
  blastOctreeState!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                    sameAs = sameAs, checks = backendChecks(ex))
end

caseC8() = [blastAMR("C8", serialExec)]

# ------------------------------------------------------------------ C9 ------
# cylinder_shock_walls_2D at its coarsest level, all three wall treatments: cut
# cells, a blocked grid with SlipWall, and a blocked grid with GhostCellWall.

const CYL = (NW = 4, x = 0.35, y = 0.5, r = 0.09, xShock = 0.15, M = 2.0)

cylMeshN(L) = 2^L + 2 * CYL.NW
function cylFluidBox(L)
  h = 1.0 / cylMeshN(L)
  return [CYL.NW * h, CYL.NW * h], [1 - CYL.NW * h, 1 - CYL.NW * h]
end

function cylTube(L)
  lo, hi = cylFluidBox(L)
  return Oblique.CSGUnion(Oblique.Halfspace([lo[1], 0.0], [1.0, 0.0]; tag = 1),
                      Oblique.Halfspace([hi[1], 0.0], [-1.0, 0.0]; tag = 2),
                      Oblique.Halfspace([0.0, lo[2]], [0.0, 1.0]; tag = 3),
                      Oblique.Halfspace([0.0, hi[2]], [0.0, -1.0]; tag = 3),
                      Oblique.Sphere([CYL.x, CYL.y], CYL.r; tag = 4))
end

function cylPostShock(gamma)
  a1  = sqrt(gamma * 1.0e5 / 1.0)
  rho = ((gamma + 1) * CYL.M^2) / ((gamma - 1) * CYL.M^2 + 2)
  P   = 1.0e5 * (2 * gamma * CYL.M^2 - (gamma - 1)) / (gamma + 1)
  us  = CYL.M * a1
  return rho, us * (1 - 1.0 / rho), P
end

function cylForce(grid, integ, treatment)
  iP = Oblique.layout(integ.physics).iP
  fx = fy = 0.0
  if treatment === :cut
    for k = 1:length(grid.cut)
      c = grid.cut.cutCell[k]
      Oblique.isOwned(grid, c) || continue
      P   = integ.V[c, iP]
      fx += P * grid.cut.wallAreaVec[k, 1]
      fy += P * grid.cut.wallAreaVec[k, 2]
    end
  else
    grp = grid.boundaryGroup[:cylinder]
    for ib = 1:grp.nf
      d  = Oblique.cellCentroid(grid, grp.gcell[ib]) - Oblique.cellCentroid(grid, grp.bcell[ib])
      n  = d / sqrt(sum(abs2, d))
      A  = Oblique.faceArea(grid, grp.bface[ib])
      P  = integ.V[grp.bcell[ib], iP]
      fx += P * A * n[1]
      fy += P * A * n[2]
    end
  end
  return fx, fy
end

function cylinder(name, treatment, execFor; L = 4, tEnd = 4.0e-4, sameAs = "", near = "",
                  T::Type{F} = Float64) where {F}
  rho2, u2, P2 = cylPostShock(1.4)
  inflow = Oblique.Inlet(pressure = P2, density = rho2, velocity = [u2, 0.0])
  if treatment === :cut
    lo, hi = cylFluidBox(L)
    grid = Oblique.OctreeGrid(lo, hi; level = L)
    Oblique.embedBoundary!(grid, Oblique.Sphere([CYL.x, CYL.y], CYL.r); names = :cylinder)
    Oblique.setBC!(grid, :left, inflow)
    for s in (:right, :top, :bottom, :cylinder)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
  else
    N = cylMeshN(L)
    grid, _ = Oblique.CartesianGridBlocked([N, N], [0.0, 0.0], [1.0, 1.0], cylTube(L);
                                       names = Dict(Int8(1) => :inlet, Int8(2) => :outlet,
                                                    Int8(3) => :tube, Int8(4) => :cylinder))
    Oblique.setBC!(grid, :inlet, inflow)
    Oblique.setBC!(grid, :outlet, Oblique.SlipWall())
    Oblique.setBC!(grid, :tube, Oblique.SlipWall())
    treatment === :ghost ?
      Oblique.GhostCellWall(grid.boundaryGroup[:cylinder], grid, cylTube(L)) :
      Oblique.setBC!(grid, :cylinder, Oblique.SlipWall())
  end
  ex = execFor()
  # The three walls are compared under one reconstruction, the one the
  # ghost-cell wall takes.
  problem = idealProblem(2, Oblique.RoeFlux(), Oblique.Venkatakrishnan(0.3); boundary = Oblique.CellBoundary())
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.4);
                  ws = arena(80 * max(grid.nCells, grid.nFaces), ex, T), exec = ex, hook = hook)
  for c = 1:grid.nCells
    shocked = Oblique.cellCentroid(grid, c)[1] < CYL.xShock
    idealState!(integ.U, problem.physics, c, shocked ? rho2 : 1.0, (shocked ? u2 : 0.0, 0.0),
                shocked ? P2 : 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  fx, fy = cylForce(grid, integ, treatment)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                    numbers = ["drag" => fx, "lift" => fy], sameAs = sameAs, near = near,
                    checks = backendChecks(ex))
end

caseC9() = [cylinder("C9-cut", :cut, serialExec),
            cylinder("C9-staircase", :staircase, serialExec),
            cylinder("C9-ghost", :ghost, serialExec)]

# ----------------------------------------------------------- C10 - C12 ------
# blast_regrid_2D: a mesh that follows the shock, from a uniform level-4 octree
# to level 6. No output hook and whole steps, so that a run stopped halfway and
# continued can reproduce it (C15). C12 is the same case on three ranks.

const BLAST_REGRID = (len = 2.0, base = 4, top = 6, tEnd = 1.2e-4)

function blastAdaptation()
  iP = Oblique.layout(blastOctreeProblem().physics).iP
  return Oblique.Adaptation(
    criterion    = Oblique.LohnerCriterion(s -> view(s.V, :, iP)),
    minLevel     = BLAST_REGRID.base, maxLevel = BLAST_REGRID.top,
    refineAbove  = 0.04, coarsenBelow = 0.01, bufferLayers = 1, interval = 4,
    prolongation = Oblique.LimitedLinear())
end

blastRegridTree() = Oblique.OctreeGrid([0.0, 0.0], [BLAST_REGRID.len, BLAST_REGRID.len];
                                   level = BLAST_REGRID.base, maxLevel = BLAST_REGRID.top)

# A run on 'grid' closed by walls, regridding by 'adaptation'.
function blastRegridRun(grid, adaptation; restartDir = nothing)
  wallsAll!(grid)
  return caseRun(blastOctreeProblem(), Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.3);
                 ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                 adapt = adaptation, restartDir = restartDir)
end

# The mesh is adapted to the initial condition rather than remapped onto: each
# pass reapplies it.
function blastRegridSetup!(integ, adaptation)
  centre = (0.5 * BLAST_REGRID.len, 0.5 * BLAST_REGRID.len)
  blastOctreeState!(integ; centre = centre)
  for pass = 1:(BLAST_REGRID.top - BLAST_REGRID.base)
    st = Oblique.regrid!(integ, adaptation)
    blastOctreeState!(integ; centre = centre)
    st.changed || break
  end
  return integ
end

levelNumbers(hist) = ["cells at level $(l - 1)" => Float64(hist[l]) for l in eachindex(hist)]

function caseC10()
  grid       = blastRegridTree()
  adaptation = blastAdaptation()
  integ = blastRegridSetup!(blastRegridRun(grid, adaptation), adaptation)
  t = Oblique.solve!(integ, BLAST_REGRID.tEnd)
  return [makeResult("C10", ownedRows(grid, integ.U), t, integ.step;
                     numbers = levelNumbers(Oblique.levelHistogram(grid)))]
end

function caseC12(; nR = 3)
  tree = blastRegridTree()
  grids, world = Oblique.loopbackOctreeGrids(tree, Oblique.mortonPartition(tree, nR);
                   haloDepth = Oblique.haloDepth(blastOctreeProblem(), Oblique.MUSCLHancock()))
  integs = Vector{Any}(undef, nR)
  adaptation = blastAdaptation()
  Oblique.lockstep(world) do r
    integs[r] = blastRegridSetup!(blastRegridRun(grids[r], adaptation), adaptation)
  end
  t = solveRanks!(integs, world, BLAST_REGRID.tEnd)
  hist = zeros(Int, BLAST_REGRID.top + 1)
  Oblique.lockstep(world) do r
    h = Oblique.levelHistogram(grids[r])
    r == 1 && (hist .= h)
  end
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r = 1:nR])
  return [makeResult("C12", rows, t, integs[1].step; numbers = levelNumbers(hist),
                     sameAs = "C10")]
end

# ----------------------------------------------------------------- C11 ------
# wedge_cut_2D: a regrid with an embedded body, refined at the body and at the
# shock, with an output hook whose refresh the regrid then reads.

function caseC11(; tEnd = 7.0e-4)
  gam, M, theta, xa = 1.4, 2.5, deg2rad(15.0), 0.2
  ramp = Oblique.Halfspace([xa, 0.0], [-sin(theta), cos(theta)])
  problem = idealProblem(2, Oblique.RoeFlux(), Oblique.BarthJespersen())
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
  Oblique.embedBoundary!(grid, ramp; names = :ramp)
  u1 = M * sqrt(gam * 1.0e5 / 1.0)
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.0, velocity = [u1, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = 1.0e5))
  for s in (:top, :bottom, :ramp)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  iP = Oblique.layout(problem.physics).iP
  adaptation = Oblique.Adaptation(
    criterion = Oblique.MaxCriterion(Oblique.GeometryCriterion(ramp; layers = 2.0),
                                 Oblique.LohnerCriterion(s -> view(s.V, :, iP))),
    minLevel = 4, maxLevel = 6, refineAbove = 0.45, coarsenBelow = 0.2,
    bufferLayers = 1, interval = 4)
  hook, log = hookRecorder(maxPressure, tEnd / 6)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.8);
                  ws = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces)), hook = hook,
                  adapt = adaptation)
  for c = 1:grid.nCells
    idealState!(integ.U, problem.physics, c, 1.0, (u1, 0.0), 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  rep = Oblique.cutReport(grid.cut)
  return [makeResult("C11", ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                     numbers = vcat(levelNumbers(Oblique.levelHistogram(grid)),
                                    ["cut cells" => Float64(length(grid.cut)),
                                     "smallest volume fraction" => rep.minFraction]))]
end

# ----------------------------------------------------------------- C13 ------
# heat_gaussian_2D and heat_pipe_cut_2D: explicit and implicit diffusion, DirectLU and
# BiCGStab, and the corrected face gradient on cut cells. A length is a count of
# the run's own stable steps.

function blob(name, scheme, Fo, execFor; nSteps = 12, sameAs = "", near = "",
              T::Type{F} = Float64) where {F}
  grid = Oblique.CartesianGrid([30, 18], [0.0, 0.0], [1.0, 0.6])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  ex = execFor()
  problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 60.0, rhoCapacity = 6000.0)),
                        Oblique.DiffusionFV())
  control = Oblique.StepControl(fo = Fo)
  tEnd = nSteps * Oblique.diffusionStableStep(problem, scheme, control, grid)
  hook, log = hookRecorder(maxFirst, tEnd / 3)
  integ = caseRun(problem, scheme, grid, control; ws = arena(20 * grid.nCells, ex, T),
                  exec = ex, hook = hook)
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)
    integ.U[c, 1] = 20.0 + 100.0 * exp(-((p[1] - 0.5)^2 + (p[2] - 0.3)^2) / (2 * 0.1^2))
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                    sameAs = sameAs, near = near, checks = backendChecks(ex))
end

const PIPE = (lambda = 45.0, rhocp = 3.6e6, rIn = 0.05, rOut = 0.12, TIn = 500.0,
              TOut = 50.0, box = 0.30)

function pipeWallHeat(grid, integ, name)
  g = grid.boundaryGroup[name]
  model = Oblique.ConstantDiffusion(lambda = PIPE.lambda, rhoCapacity = PIPE.rhocp)
  return sum(Oblique.faceConductance(model, grid, g.bface[ib]) *
             (integ.U[g.gcell[ib], 1] - integ.U[g.bcell[ib], 1]) * PIPE.rhocp
             for ib = 1:g.nf)
end

function pipe(name, solver, execFor; level = 4, nSteps = 8, sameAs = "", near = "",
              T::Type{F} = Float64) where {F}
  ctr  = [0.5 * PIPE.box, 0.5 * PIPE.box]
  geom = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr, PIPE.rIn), 1),
                      Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr, PIPE.rOut)), 2))
  grid = Oblique.OctreeGrid([0.0, 0.0], [PIPE.box, PIPE.box]; level = level)
  Oblique.embedBoundary!(grid, geom; names = Dict(Int8(1) => :bore, Int8(2) => :skin),
                     redistribute = false)
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  Oblique.setBC!(grid, :bore, Oblique.FixedValue(PIPE.TIn))
  Oblique.setBC!(grid, :skin, Oblique.FixedValue(PIPE.TOut))
  ex = execFor()
  problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = PIPE.lambda,
                                                            rhoCapacity = PIPE.rhocp)),
                        Oblique.DiffusionFV(faceGradient = Oblique.Corrected()))
  scheme  = Oblique.ImplicitEuler(solver)
  control = Oblique.StepControl(fo = 100.0)
  tEnd = nSteps * Oblique.diffusionStableStep(problem, scheme, control, grid)
  hook, log = hookRecorder(maxFirst, tEnd / 3)
  integ = caseRun(problem, scheme, grid, control; ws = arena(60 * grid.nCells, ex, T),
                  exec = ex, hook = hook)
  fill!(integ.U, PIPE.TOut)
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  numbers = ["heat load, bore" => pipeWallHeat(grid, integ, :bore)]
  op = integ.data.cache.operator
  op isa Oblique.DiffusionOperator && push!(numbers, "solver iterations" => Float64(op.totalIterations))
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                    numbers = numbers, sameAs = sameAs, near = near,
                    checks = backendChecks(ex))
end

caseC13() = [blob("C13-explicit", Oblique.EulerExplicit(), 0.2, serialExec),
             blob("C13-directlu", Oblique.ImplicitEuler(Oblique.DirectLU()), 20.0, serialExec),
             pipe("C13-pipe-bicgstab", Oblique.BiCGStab(), serialExec),
             pipe("C13-pipe-deferred", Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2),
                  serialExec)]

# ----------------------------------------------------------------- C14 ------
# C1, C8, C9 (cut) and C13 again under CheckedExec and under MirrorExec: the
# same numbers, every loop body admissible on a device, and nothing it
# captured left on the host. The assembled solvers and preconditioners are
# host-side by design, so the pipe runs under an unpreconditioned BiCGStab.

function caseC14()
  res = CaseResult[]
  for (tag, ex) in (("checked", checkedExec), ("mirror", mirrorExec))
    push!(res, blastCartesian("C14-C1-$tag", ex; sameAs = "C1"))
    push!(res, blastAMR("C14-C8-$tag", ex; sameAs = "C8"))
    push!(res, cylinder("C14-C9-cut-$tag", :cut, ex; sameAs = "C9-cut"))
    push!(res, blob("C14-C13-explicit-$tag", Oblique.EulerExplicit(), 0.2, ex;
                    sameAs = "C13-explicit"))
    push!(res, pipe("C14-C13-pipe-bicgstab-$tag", Oblique.BiCGStab(), ex;
                    sameAs = "C13-pipe-bicgstab"))
  end
  return res
end

# ----------------------------------------------------------------- C15 ------
# C10 stopped halfway, written, read back into a rebuilt problem and continued:
# the uninterrupted C10, bit for bit, including the regrids after the restart.

function caseC15()
  adaptation = blastAdaptation()
  dir = mktempdir()
  try
    half = blastRegridSetup!(blastRegridRun(blastRegridTree(), adaptation; restartDir = dir),
                             adaptation)
    Oblique.solve!(half, 0.5 * BLAST_REGRID.tEnd)
    n     = Oblique.latestRestartStep(dir)
    grid2 = Oblique.restartGrid(dir, n)
    integ = blastRegridRun(grid2, adaptation)
    r = Oblique.readRestart!(integ, dir, n)
    t = Oblique.solve!(integ, BLAST_REGRID.tEnd)
    return [makeResult("C15", ownedRows(grid2, integ.U), t, integ.step;
                       numbers = vcat(levelNumbers(Oblique.levelHistogram(grid2)),
                                      ["restarted at step" => Float64(r.step)]),
                       sameAs = "C10")]
  finally
    rm(dir; recursive = true, force = true)
  end
end

# ----------------------------------------------------------------- C16 ------
# C1, C9 (cut) and C13 with a Float32 state, from the same Float64 numbers:
# each near its Float64 twin, and C1 again under CheckedExec, where a loop body
# that widens the Float32 state is a failed check. The Krylov solve is asked for
# a tolerance Float32 can reach.

function caseC16()
  T = Float32
  return [blastCartesian("C16-C1", serialExec; T = T, near = "C1"),
          blastCartesian("C16-C1-checked", checkedExec; T = T, sameAs = "C16-C1"),
          cylinder("C16-C9-cut", :cut, serialExec; T = T, near = "C9-cut"),
          blob("C16-C13-explicit", Oblique.EulerExplicit(), 0.2, serialExec; T = T,
               near = "C13-explicit"),
          pipe("C16-C13-pipe-bicgstab", Oblique.BiCGStab(tol = 1.0e-5), serialExec; T = T,
               near = "C13-pipe-bicgstab"),
          pipe("C16-C13-pipe-deferred", Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2),
               serialExec; T = T, near = "C13-pipe-deferred")]
end

# ----------------------------------------------------------------- C17 ------
# lid_cavity_2D, shortened: the lid-driven cavity at Re 100 from rest, forty PISO
# steps. On the box, linear upwind with Venkatakrishnan's limiter and BiCGStab
# with Jacobi for the momentum; on a refined tree, Barth and Jespersen's
# limiter, the corrected face gradient with its non-orthogonal correctors, the
# conservative form and a Gauss-Seidel predictor. The pressure is solved
# directly, so its iterations are 0 (DirectLU); the numbers are the profile
# values at the cavity's centre.

function cavity(name, grid, convection, faceGradient, momentumSolver)
  Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01)
  space   = Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  hook, log = hookRecorder(maxFirst, 0.5)
  integ = caseRun(Oblique.Problem(physics, space),
                  Oblique.PISO(momentumSolver = momentumSolver, pressureSolver = Oblique.DirectLU()), grid,
                  Oblique.StepControl(cfl = 2.0); ws = arena(200 * grid.nCells, serialExec()),
                  hook = hook)
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  for _ = 1:40
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  # The owned cell holding a point just above and right of the centre.
  holds(c, x) = (vs = [Oblique.cellVertex(grid, c, i) for i = 1:Oblique.nCellVerts(grid, c)];
                 all(minimum(v[d] for v in vs) <= x[d] <= maximum(v[d] for v in vs) for d = 1:2))
  centre = findfirst(c -> holds(c, (0.5 + 1e-9, 0.5 + 1e-9)), Oblique.ownedCells(grid))
  numbers = ["u beside the centre" => integ.U[Oblique.ownedCells(grid)[centre], 1],
             "flux divergence" => maximum(abs(Oblique.netOutflow(grid, c, integ.data.cache.flux))
                                          for c in Oblique.ownedCells(grid))]
  return makeResult(name, ownedRows(grid, integ.U), integ.t, integ.step;
                    hooks = hookMatrix(log), numbers = numbers)
end

caseC17() =
  [cavity("C17-box", Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]),
          Oblique.LinearUpwind(Oblique.Venkatakrishnan(5.0)), Oblique.Uncorrected(),
          Oblique.BiCGStab(preconditioner = Oblique.Jacobi())),
   cavity("C17-tree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2),
          Oblique.LinearUpwind(Oblique.BarthJespersen(); form = Oblique.Conservative()), Oblique.Corrected(),
          Oblique.GaussSeidel(nSweeps = 4, symmetric = true))]

# ----------------------------------------------------------------- C18 ------
# A Mach 6 stream entering from rest over a cut cylinder, the bow shock forming:
# each flux built beside Roe's, and three of them threaded or on three ranks. The
# drag and lift are summed over the cut cells in key order, so a decomposed
# run's equal the serial. Rusanov's flux takes a CFL number of 0.2: the first
# step is the gas at rest's, and its dissipation at the inlet face runs at the
# stream's speed, 6.5 times the sound speed there, which at 0.4 empties the
# first cell's pressure.

const BOW = (M = 6.0, R = 1.0, half = 2.0, level = 5)

bowTree() = Oblique.OctreeGrid([-BOW.half, -BOW.half], [BOW.half, BOW.half]; level = BOW.level)
bowProblem(flux) = Oblique.Problem(Oblique.Euler(dim = 2, thermo = IDEAL),
                               Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.BarthJespersen(),
                                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                reconstructVars = Oblique.PrimitiveVars()))

function bowConditions!(grid)
  u1 = BOW.M * sqrt(IDEAL.gamma * 1.0e5 / 1.0)
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.0, velocity = [u1, 0.0]))
  for s in (:right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
  Oblique.setBC!(grid, :cylinder, Oblique.SlipWall())
end

function bowRun(grid, problem, ex, hook; cfl = 0.4)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = cfl);
                  ws = arena(100 * max(grid.nCells, grid.nFaces), ex), exec = ex, hook = hook)
  for c = 1:grid.nCells
    idealState!(integ.U, problem.physics, c, 1.0, (0.0, 0.0), 1.0e5)
  end
  Oblique.sync!(integ)
  return integ
end

# Each owned cut cell's pressure force on the body, under its key.
function bowForces(grid, integ)
  iP = Oblique.layout(integ.physics).iP
  return [(Oblique.domainCellId(grid, grid.cut.cutCell[k]),
           integ.V[grid.cut.cutCell[k], iP] * grid.cut.wallAreaVec[k, 1],
           integ.V[grid.cut.cutCell[k], iP] * grid.cut.wallAreaVec[k, 2])
          for k = 1:length(grid.cut) if Oblique.isOwned(grid, grid.cut.cutCell[k])]
end

function forceNumbers(parts)
  forces = sort(reduce(vcat, parts); by = first)
  fx = fy = 0.0
  for (_, x, y) in forces
    fx += x
    fy += y
  end
  return ["drag" => fx, "lift" => fy]
end

function bowShock(name, flux, execFor; nR = 1, sameAs = "", cfl = 0.4)
  problem = bowProblem(flux)
  tEnd = 6 * BOW.R / (BOW.M * sqrt(IDEAL.gamma * 1.0e5))
  if nR == 1
    grid = bowTree()
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.0, 0.0], BOW.R); names = :cylinder)
    bowConditions!(grid)
    ex = execFor()
    hook, log = hookRecorder(maxPressure, tEnd / 4)
    integ = bowRun(grid, problem, ex, hook; cfl = cfl)
    t = Oblique.solve!(integ, tEnd)
    return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log),
                      numbers = forceNumbers([bowForces(grid, integ)]), sameAs = sameAs,
                      checks = backendChecks(ex))
  end
  tree = bowTree()
  grids, world = Oblique.loopbackOctreeGrids(tree, Oblique.mortonPartition(tree, nR);
                   haloDepth = Oblique.embeddedHaloDepth(problem, Oblique.MUSCLHancock()))
  Oblique.lockstep(world) do r
    Oblique.embedBoundary!(grids[r], Oblique.Sphere([0.0, 0.0], BOW.R); names = :cylinder)
  end
  foreach(bowConditions!, grids)
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integs = [caseRun(problem, Oblique.MUSCLHancock(), grids[r], Oblique.StepControl(cfl = cfl);
                    ws = arena(100 * max(grids[r].nCells, grids[r].nFaces), serialExec()),
                    hook = hook) for r = 1:nR]
  Oblique.lockstep(world) do r
    for c = 1:grids[r].nCells
      idealState!(integs[r].U, problem.physics, c, 1.0, (0.0, 0.0), 1.0e5)
    end
    Oblique.sync!(integs[r])
  end
  t = solveRanks!(integs, world, tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r = 1:nR])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log),
                    numbers = forceNumbers([bowForces(grids[r], integs[r]) for r = 1:nR]),
                    sameAs = sameAs)
end

caseC18() = [bowShock("C18-ausm+", Oblique.AUSMPlusFlux(), serialExec),
             bowShock("C18-slau2", Oblique.SLAU2Flux(), serialExec),
             bowShock("C18-slau2-threaded", Oblique.SLAU2Flux(), threadedExec; sameAs = "C18-slau2"),
             bowShock("C18-slau2-ranks", Oblique.SLAU2Flux(), serialExec; nR = 3,
                      sameAs = "C18-slau2"),
             bowShock("C18-hllc", Oblique.HLLCFlux(), serialExec),
             bowShock("C18-hllc-lm", Oblique.HLLCLMFlux(), serialExec),
             bowShock("C18-hllc-lm-threaded", Oblique.HLLCLMFlux(), threadedExec;
                      sameAs = "C18-hllc-lm"),
             bowShock("C18-rusanov", Oblique.RusanovFlux(), serialExec; cfl = 0.2),
             bowShock("C18-central-upwind", Oblique.CentralUpwindFlux(), serialExec),
             bowShock("C18-central-upwind-ranks", Oblique.CentralUpwindFlux(), serialExec; nR = 3,
                      sameAs = "C18-central-upwind")]

# ----------------------------------------------------------------- C19 ------
# Meshes OpenFOAM made ('test/data/openfoam'): a blast in skewed polyhedra closed
# by walls, and a pulse carried across polyhedra cyclic on every side, whose
# serial grid exchanges with itself, threaded and on the four ranks OpenFOAM's
# decomposePar chose; and a vortex on the periodic polyhedra under PISO in 3D,
# the pressure solved directly.

foamCase(name) = joinpath(@__DIR__, "..", "data", "openfoam", name)

function foamBlast()
  grid = Oblique.readPolyMesh(foamCase("dualCube8"))
  wallsAll!(grid)
  problem = idealProblem(3, Oblique.RoeFlux(), Oblique.BarthJespersen())
  tEnd = 3.0e-4
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.3);
                  ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    inside = sum((x[d] - 0.35)^2 for d = 1:3) <= 0.2^2
    idealState!(integ.U, problem.physics, c, inside ? 1.0 : 0.125, (0.0, 0.0, 0.0),
                inside ? 1.0e6 : 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult("C19-polyhedra", ownedRows(grid, integ.U), t, integ.step;
                    hooks = hookMatrix(log))
end

function foamPulse!(integ, grid)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    b = exp(-sum((x[d] - 0.5)^2 for d = 1:3) / 0.02)
    idealState!(integ.U, integ.physics, c, 1.2 * (1 + 0.5b), (80.0, -50.0, 30.0), 1.0e5 * (1 + 0.8b))
  end
  Oblique.sync!(integ)
  return
end

function foamPeriodic(name, execFor; nR = 1, sameAs = "")
  problem = idealProblem(3, Oblique.SLAU2Flux(), Oblique.Venkatakrishnan(0.3))
  control = Oblique.StepControl(cfl = 0.4)
  tEnd = 4.0e-4
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  whole = Oblique.readPolyMesh(foamCase("cyclicCube8"))
  if nR == 1
    ex = execFor()
    integ = caseRun(problem, Oblique.MUSCLHancock(), whole, control;
                    ws = arena(65 * max(whole.nCells, whole.nFaces), ex), exec = ex, hook = hook)
    foamPulse!(integ, whole)
    t = Oblique.solve!(integ, tEnd)
    return makeResult(name, ownedRows(whole, integ.U), t, integ.step; hooks = hookMatrix(log),
                      sameAs = sameAs, checks = backendChecks(ex))
  end
  grids, world = Oblique.loopbackUnstructGrids(whole, Oblique.readCellDecomposition(foamCase("cyclicCube8"));
                                           haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
  nR == length(grids) || error("OpenFOAM's decomposition has ", length(grids), " ranks")
  integs = [caseRun(problem, Oblique.MUSCLHancock(), g, control;
                    ws = Oblique.Workspace(65 * max(g.nCells, g.nFaces)), hook = hook) for g in grids]
  Oblique.lockstep(world) do r
    foamPulse!(integs[r], grids[r])
  end
  t = solveRanks!(integs, world, tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r = 1:nR])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs)
end

function foamVortex()
  grid    = Oblique.readPolyMesh(foamCase("cyclicCube4"))
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 0.01)
  space   = Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                   faceGradient = Oblique.Corrected(),
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  scheme  = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                   norm = Oblique.ScaledMaxNorm()),
                     pressureSolver = Oblique.DirectLU())
  hook, log = hookRecorder(maxFirst, 0.05)
  integ = caseRun(Oblique.Problem(physics, space), scheme, grid, Oblique.StepControl(cfl = 1.0);
                  ws = arena(200 * grid.nCells, serialExec()), hook = hook)
  fill!(integ.U, 0.0)
  for c = 1:grid.nCells
    x = 2pi .* Oblique.cellCentroid(grid, c)
    integ.U[c, 1] =  sin(x[1]) * cos(x[2])
    integ.U[c, 2] = -cos(x[1]) * sin(x[2])
    integ.U[c, 3] =  0.3 * sin(x[1] + x[2])
  end
  Oblique.sync!(integ)
  for _ = 1:12
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  numbers = ["flux divergence" => maximum(abs(Oblique.netOutflow(grid, c, integ.data.cache.flux))
                                          for c in Oblique.ownedCells(grid))]
  return makeResult("C19-piso", ownedRows(grid, integ.U), integ.t, integ.step;
                    hooks = hookMatrix(log), numbers = numbers)
end

caseC19() = [foamBlast(),
             foamPeriodic("C19-periodic", serialExec),
             foamPeriodic("C19-periodic-threaded", threadedExec; sameAs = "C19-periodic"),
             foamPeriodic("C19-periodic-ranks", serialExec; nR = 4, sameAs = "C19-periodic"),
             foamVortex()]

# ------------------------------------------------------------------------------

# ----------------------------------------------------------------- C20 ------
# nozzle_1D: a duct, Anderson's nozzle fed from a reservoir ('TotalPressure') to
# an 'Outlet', the flow choking and the shock that will stand in it forming,
# under both boundary reconstructions, and on three ranks equal to its serial
# run; and a cylindrical blast in a duct whose section is the radius, closed at
# the axis by a wall of no area.

nozzleArea(x) = 1 + 2.2 * (x - 1.5)^2

nozzleProblem(boundary) =
  Oblique.Problem(Oblique.Euler(dim = 1, thermo = IDEAL),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                               gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                               reconstructVars = Oblique.PrimitiveVars(), boundary = boundary))

# The gas at rest at the reservoir's entropy, its pressure falling linearly
# from the reservoir's to the back pressure.
function nozzleRun(problem, grid, hook)
  P0, T0, Pb = 1.0e5, 300.0, 0.6784e5
  Oblique.setBC!(grid, :left, Oblique.TotalPressure(totalPressure = P0, totalTemperature = T0,
                                            velocity = [0.0]))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = Pb))
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.8);
                  ws = Oblique.Workspace(60 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    P = P0 + (Pb - P0) * Oblique.cellCentroid(grid, c)[1] / 3
    T = T0 * (P / P0)^((IDEAL.gamma - 1) / IDEAL.gamma)
    idealState!(integ.U, problem.physics, c, P / (IDEAL.R * T), (0.0,), P)
  end
  Oblique.sync!(integ)
  return integ
end

function nozzle(name, boundary; nR = 1, sameAs = "", tEnd = 0.03)
  problem = nozzleProblem(boundary)
  hook, log = hookRecorder(maxPressure, tEnd / 5)
  whole = Oblique.UnstructGrid(range(0.0, 3.0, length = 61); area = nozzleArea)
  if nR == 1
    integ = nozzleRun(problem, whole, hook)
    t = Oblique.solve!(integ, tEnd)
    return makeResult(name, ownedRows(whole, integ.U), t, integ.step; hooks = hookMatrix(log),
                      sameAs = sameAs)
  end
  grids, world = Oblique.loopbackUnstructGrids(whole, Oblique.blockPartition(whole, nR);
                                           haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
  integs = Vector{Any}(undef, nR)
  Oblique.lockstep(world) do r
    integs[r] = nozzleRun(problem, grids[r], hook)
  end
  t = solveRanks!(integs, world, tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r = 1:nR])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs)
end

function radialBlast(; tEnd = 1.0e-4)
  grid = Oblique.UnstructGrid(range(0.0, 0.5, length = 101); area = identity)
  wallsAll!(grid)
  problem = idealProblem(1, Oblique.RoeFlux(), Oblique.VanLeer(), Oblique.LeastSquares(Oblique.FaceNeighbours()))
  hook, log = hookRecorder(maxPressure, tEnd / 5)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.3);
                  ws = Oblique.Workspace(60 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    inside = Oblique.cellCentroid(grid, c)[1] <= 0.15
    idealState!(integ.U, problem.physics, c, inside ? 1.0 : 0.125, (0.0,), inside ? 1.0e6 : 1.0e5)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult("C20-radial", ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

caseC20() = [nozzle("C20-face", Oblique.FaceBoundary()),
             nozzle("C20-cell", Oblique.CellBoundary()),
             nozzle("C20-face-ranks", Oblique.FaceBoundary(); nR = 3, sameAs = "C20-face"),
             radialBlast()]

# ----------------------------------------------------------------- C21 ------
# Meshes of blocks, so the mesher's points, cells and faces and their order are
# held from one commit to the next: forward_step_2D's three blocks under AUSM+
# at h = 1/20; cylinder_incompressible_2D's twelve, their edges arcs and one
# grading in two sections, and backward_step_2D's two, graded to their walls,
# under PISO at Re 40 and 800. The numbers are the cylinder's drag and lift.

const STEP_GAS = Oblique.IdealGas(Cp = 2.5, gamma = 1.4)         # the sound speed 1 at T = 1

function forwardStepBlocks()
  n = 20
  v = [0.0 0.0; 0.6 0.0; 0.0 0.2; 0.6 0.2; 3.0 0.2; 0.0 1.0; 0.6 1.0; 3.0 1.0]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 4, 3), (6n ÷ 10, 2n ÷ 10)),
                           Oblique.MeshBlock((3, 4, 7, 6), (6n ÷ 10, 8n ÷ 10)),
                           Oblique.MeshBlock((4, 5, 8, 7), (24n ÷ 10, 8n ÷ 10))];
                       patches = [:inlet    => [(1, 3), (3, 6)], :outlet => [(5, 8)],
                                  :bottom   => [(1, 2)], :top => [(6, 7), (7, 8)],
                                  :obstacle => [(2, 4), (4, 5)]])
  grid = Oblique.UnstructGrid(mesh)
  Oblique.setBC!(grid, :inlet, Oblique.Inlet(pressure = 1.0, density = 1.4, velocity = [3.0, 0.0]))
  Oblique.setBC!(grid, :outlet, Oblique.Zerograd())
  for wall in (:bottom, :top, :obstacle)
    Oblique.setBC!(grid, wall, Oblique.SlipWall())
  end
  return grid
end

function forwardStep(; tEnd = 0.4)
  grid    = forwardStepBlocks()
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = STEP_GAS),
                        Oblique.FiniteVolume(flux = Oblique.AUSMPlusFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         reconstructVars = Oblique.PrimitiveVars()))
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.MUSCLHancock(), grid, Oblique.StepControl(cfl = 0.4);
                  ws = arena(65 * max(grid.nCells, grid.nFaces), serialExec()), hook = hook)
  for c = 1:grid.nCells
    idealState!(integ.U, problem.physics, c, 1.4, (3.0, 0.0), 1.0)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult("C21-forward-step", ownedRows(grid, integ.U), t, integ.step;
                    hooks = hookMatrix(log))
end

function cylinderBlocks(; down = [(3.25, 6, 1.0), (28.0, 6, 12.0)],
                        outlet = Oblique.PressureOutlet(pressure = 0.0))
  c, r, a = 32.0, 0.5, 0.75
  x = [0.0, c - a, c + a, c + a + sum(first, down)]
  y = [0.0, c - a, c + a, 64.0]
  p(i, j) = i + 4 * (j - 1)
  s = r / sqrt(2)
  v = [[x[i] for j = 1:4 for i = 1:4] [y[j] for j = 1:4 for i = 1:4];
       c+s c-s; c+s c+s; c-s c+s; c-s c-s]
  ring, outer = (17, 18, 19, 20), (p(3, 2), p(3, 3), p(2, 3), p(2, 2))
  nxt(m) = m % 4 + 1
  arc(m, radius) = (c + radius * cos((m - 1) * pi / 2), c + radius * sin((m - 1) * pi / 2))
  nx, ny = (8, 6, sum(t -> t[2], down)), (8, 6, 8)
  gx = (1 / 12, 1.0, down)
  gy = (1 / 12, 1.0, 12.0)
  blocks = [[Oblique.MeshBlock((ring[m], outer[m], outer[nxt(m)], ring[nxt(m)]), (4, 6);
                           grading = (2.0, 1.0)) for m = 1:4];
            [Oblique.MeshBlock((p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)), (nx[i], ny[j]);
                           grading = (gx[i], gy[j])) for j = 1:3 for i = 1:3 if (i, j) != (2, 2)]]
  mesh = Oblique.BlockMesh(v, blocks;
    edges   = [[Oblique.ArcEdge(ring[m], ring[nxt(m)], arc(m, r)) for m = 1:4];
               [Oblique.ArcEdge(outer[m], outer[nxt(m)], arc(m, a * sqrt(2))) for m = 1:4]],
    patches = [:left     => [(p(1, j), p(1, j + 1)) for j = 1:3],
               :right    => [(p(4, j), p(4, j + 1)) for j = 1:3],
               :bottom   => [(p(i, 1), p(i + 1, 1)) for i = 1:3],
               :top      => [(p(i, 4), p(i + 1, 4)) for i = 1:3],
               :cylinder => [(ring[m], ring[nxt(m)]) for m = 1:4]])
  grid = Oblique.UnstructGrid(mesh)
  conditionsOfCylinder!(grid; outlet = outlet)
  return grid
end

function conditionsOfCylinder!(grid; outlet = Oblique.PressureOutlet(pressure = 0.0),
                               inflow = Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  haskey(grid.boundaryGroup, :left) && Oblique.setBC!(grid, :left, inflow)
  haskey(grid.boundaryGroup, :right) && Oblique.setBC!(grid, :right, outlet)
  for side in (:top, :bottom)
    haskey(grid.boundaryGroup, side) && Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  haskey(grid.boundaryGroup, :cylinder) && Oblique.setBC!(grid, :cylinder, Oblique.NoSlipWall())
  return grid
end

function cylinderOnBlocks(; steps = 30)
  grid    = cylinderBlocks()
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 40)
  space   = Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                   faceGradient = Oblique.Corrected())
  hook, log = hookRecorder(maxFirst, 1.0)
  integ = caseRun(Oblique.Problem(physics, space),
                  Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)), grid,
                  Oblique.StepControl(cfl = 1.0); ws = arena(200 * grid.nCells, serialExec()),
                  hook = hook)
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
  end
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  force = Oblique.surfaceLoads(integ, :cylinder).force
  return makeResult("C21-cylinder", ownedRows(grid, integ.U), integ.t, integ.step;
                    hooks = hookMatrix(log), numbers = ["drag" => 2 * force[1], "lift" => 2 * force[2]])
end

function backwardStep(; steps = 40)
  n = 4
  v = [0.0 -0.5; 30.0 -0.5; 30.0 0.0; 0.0 0.0; 30.0 0.5; 0.0 0.5]
  gy = [(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 3, 4), (12n, n); grading = (8.0, gy)),
                           Oblique.MeshBlock((4, 3, 5, 6), (12n, n); grading = (8.0, gy))];
                       patches = [:inlet  => [(4, 6)], :step => [(1, 4)],
                                  :outlet => [(2, 3), (3, 5)], :bottom => [(1, 2)],
                                  :top    => [(5, 6)]])
  grid = Oblique.UnstructGrid(mesh)
  Oblique.setBC!(grid, :inlet, Oblique.VelocityInlet(velocity = x -> (24 * x[2] * (0.5 - x[2]), 0.0)))
  Oblique.setBC!(grid, :outlet, Oblique.PressureOutlet(pressure = 0.0))
  for wall in (:step, :bottom, :top)
    Oblique.setBC!(grid, wall, Oblique.NoSlipWall())
  end
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 800)
  space   = Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  hook, log = hookRecorder(maxFirst, 5.0)
  integ = caseRun(Oblique.Problem(physics, space),
                  Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)), grid,
                  Oblique.StepControl(cfl = 12.0); ws = arena(200 * grid.nCells, serialExec()),
                  hook = hook)
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return makeResult("C21-backward-step", ownedRows(grid, integ.U), integ.t, integ.step;
                    hooks = hookMatrix(log))
end

caseC21() = [forwardStep(), cylinderOnBlocks(), backwardStep()]

# ----------------------------------------------------------------- C22 ------
# taylor_green_3D: the finite-difference space, KEEP's split flux and the
# transport terms at order 6, on a periodic 16^3 box built as a one-rank
# decomposed one; threaded equal to serial.

function taylorGreen(name, execFor; sameAs = "", tEnd = 0.5)
  physics = Oblique.NavierStokes(dim = 3, thermo = Oblique.IdealGas(Cp = 3.5, gamma = 1.4),
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1 / 1600), Pr = 0.71))
  problem = Oblique.Problem(physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  scheme  = Oblique.SSPRK3()
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([16, 16, 16], [0.0, 0.0, 0.0], [2pi, 2pi, 2pi];
                                                        nRanks = 1, periodic = (true, true, true),
                                                        haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  hook, log = hookRecorder(maxPressure, tEnd / 5)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 2.0, endPolicy = Oblique.LandOnEnd());
                  ws = Oblique.Workspace(250 * max(grid.nCells, grid.nFaces)), exec = execFor(), hook = hook)
  p0 = 1 / (1.4 * 0.01)
  for c = 1:grid.nCells
    x, y, z = Oblique.cellCentroid(grid, c)
    p = p0 + (cos(2x) + cos(2y)) * (cos(2z) + 2) / 16
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, p / p0,
                                   [sin(x) * cos(y) * cos(z), -cos(x) * sin(y) * cos(z), 0.0], p0, Float64[])
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log), sameAs = sameAs)
end

caseC22() = [taylorGreen("C22-serial", serialExec),
             taylorGreen("C22-threads", threadedExec; sameAs = "C22-serial")]

# ----------------------------------------------------------------- C23 ------
# flame_turbulence_2D: a one-step flame with viscosity, conduction and Fick's
# diffusion at order 6, entering through a NonReflectingInlet and leaving
# through a NonReflectingOutlet; in a tube, and on a strip periodic across with
# a solenoidal field from a streamfunction; the strip threaded equal to serial.

function flameProblem(dim)
  gas  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  rho0 = 1.0e5 / (Oblique.gasConstant(gas; Y = [0.0]) * 300.0)
  physics = Oblique.NavierStokes(dim = dim, thermo = gas, nScalars = 1,
                             source = Oblique.OneStepReaction(A = 5.5e8, Ta = 5.0e3),
                             transport = Oblique.CompositeTransport(
                               Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.5e-4), Pr = 0.72),
                               Oblique.FickianDiffusion(diffusivity = 2.5e-4 / (rho0 * 0.72))))
  return Oblique.Problem(physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), rho0
end

function flameOpenEnds!(grid, len, dim)
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [17.34; zeros(dim - 1)], temperature = 300.0,
                                                 Y = [0.0], length = len, sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = len))
end

# The flame's tanh at x = xf, the gas moving at 17.34 m/s in the fresh gas,
# with (du, dv) on top.
function flameState!(U, physics, c, rho0, x, xf; du = 0.0, dv = nothing)
  gas = physics.thermo
  Y   = 0.5 * (1 + tanh((x - xf) / 21.5e-6))
  T   = 300.0 + 1000 * Y
  rho = 1.0e5 / (Oblique.gasConstant(gas; Y = [Y]) * T)
  vel = dv === nothing ? [rho0 * 17.34 / rho] : [rho0 * 17.34 / rho + du, dv]
  Oblique.setConservedFromPrimitive!(physics, U, c, rho, vel, T, [Y])
end

function laminarTube(; tEnd = 6.0e-7)
  problem, rho0 = flameProblem(1)
  grid = Oblique.CartesianGrid([50], [0.0], [0.8e-3])
  flameOpenEnds!(grid, 0.8e-3, 1)
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, Oblique.SSPRK3(), grid, Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd());
                  ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)), hook = hook)
  for c = 1:grid.nCells
    flameState!(integ.U, problem.physics, c, rho0, Oblique.cellCentroid(grid, c)[1], 0.35e-3)
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult("C23-tube", ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log))
end

function turbulentStrip(name, execFor; sameAs = "", tEnd = 2.0e-7)
  problem, rho0 = flameProblem(2)
  scheme = Oblique.SSPRK3()
  lx, ly = 1.6e-3, 0.8e-3
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([100, 50], [0.0, 0.0], [lx, ly]; nRanks = 1,
                                                        periodic = (false, true),
                                                        haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  flameOpenEnds!(grid, lx, 2)
  hook, log = hookRecorder(maxPressure, tEnd / 4)
  integ = caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd());
                  ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)), exec = execFor(), hook = hook)
  # A few modes of a streamfunction, windowed to [0.15, 1.45] mm, at about 35 m/s.
  window(x)  = (1 + tanh((x - 0.15e-3) / 0.03e-3)) * (1 + tanh((1.45e-3 - x) / 0.03e-3)) / 4
  dwindow(x) = ((1 - tanh((x - 0.15e-3) / 0.03e-3)^2) * (1 + tanh((1.45e-3 - x) / 0.03e-3)) -
                (1 + tanh((x - 0.15e-3) / 0.03e-3)) * (1 - tanh((1.45e-3 - x) / 0.03e-3)^2)) / 0.12e-3
  modes = ((2pi / lx, 2pi * 2 / ly, 0.3), (-2pi * 2 / lx, 2pi / ly, 1.7), (2pi * 3 / lx, 2pi * 3 / ly, 4.1))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    psi, psix, psiy = 0.0, 0.0, 0.0
    for (kx, ky, phase) in modes
      a = 35.0 / hypot(kx, ky)
      s, co = sincos(kx * x + ky * y + phase)
      psi += a * co; psix -= a * kx * s; psiy -= a * ky * s
    end
    flameState!(integ.U, problem.physics, c, rho0, x, 0.8e-3; du = window(x) * psiy,
                dv = -(dwindow(x) * psi + window(x) * psix))
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, tEnd)
  return makeResult(name, ownedRows(grid, integ.U), t, integ.step; hooks = hookMatrix(log), sameAs = sameAs)
end

caseC23() = [laminarTube(), turbulentStrip("C23-strip", serialExec),
             turbulentStrip("C23-strip-threads", threadedExec; sameAs = "C23-strip")]

# ----------------------------------------------------------------- C24 ------
# channel_3D, shortened: Re_tau 180 on a coarse box graded to the walls from
# Reichardt's profile, perturbed, with WALE's model. Jacobi for both solves at
# fixed sweeps, so the one-rank piece, its threaded run and two ranks are one
# run; the one-rank piece is the serial run, the box reaching across its
# periodic sides through its halo as a decomposed one does.

const CHANNEL_CASE = (N = [12, 16, 8], Re = 180.0, L = (2pi, 2.0, pi), tEnd = 0.1)

function channelCaseProblem()
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / CHANNEL_CASE.Re,
                                           subgrid = Oblique.WALE(), force = Oblique.UniformForce((1.0, 0.0, 0.0)))
  space = Oblique.PressureVelocityFV(convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving(),
                                 gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                 courant = Oblique.FaceCourant())
  return Oblique.Problem(physics, space)
end
const CHANNEL_SCHEME = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                                pressureSolver = Oblique.Jacobi(nSweeps = 200))

function channelCaseState!(grid, U)
  reichardt(yp) = log(1 + 0.4 * yp) / 0.4 + 7.8 * (1 - exp(-yp / 11) - yp / 11 * exp(-yp / 3))
  noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 2)^2) * 1.0e-2; lengths = CHANNEL_CASE.L,
                                kmax = 3, seed = 3)
  Re = CHANNEL_CASE.Re
  for c in Oblique.ownedCells(grid)
    x  = Oblique.cellCentroid(grid, c)
    yp = (1 - abs(x[2])) * Re
    n  = noise(x)
    damp = 1 - x[2]^2
    U[c, 1] = reichardt(yp) + 2.0 * cos(2pi / 500 * x[3] * Re) * yp / 30 * exp(-0.00055 * yp^2 + 0.5) +
              damp * n[1]
    U[c, 2] = damp * n[2]
    U[c, 3] = 0.08 * sin(2pi / 200 * x[1] * Re) * yp * exp(-0.00055 * yp^2) + damp * n[3]
    U[c, 4] = 0.0
  end
  return
end

function channelCase(name, nR, execFor; sameAs = "")
  problem = channelCaseProblem()
  g = 1.8
  yGrading(s) = (1 + tanh(g * (2s - 1)) / tanh(g)) / 2
  N, L = CHANNEL_CASE.N, CHANNEL_CASE.L
  dec = Oblique.CartesianDecomposition(N, [0.0, -1.0, 0.0], [L[1], 1.0, L[3]]; nRanks = nR,
                                   procs = (nR, 1, 1), periodic = (true, false, true),
                                   grading = (1, yGrading, 1),
                                   haloDepth = Oblique.haloDepth(problem, CHANNEL_SCHEME))
  grids, world = Oblique.loopbackGrids(dec)
  for grid in grids, side in (:bottom, :top)
    Oblique.setBC!(grid, side, Oblique.NoSlipWall())
  end
  hook, log = hookRecorder(maxFirst, CHANNEL_CASE.tEnd / 4)
  integs = [caseRun(problem, CHANNEL_SCHEME, grid, Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd());
                    ws = Oblique.Workspace(120 * max(grid.nCells, grid.nFaces)), exec = execFor(), hook = hook)
            for grid in grids]
  foreach(r -> channelCaseState!(grids[r], integs[r].U), eachindex(grids))
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
  t = solveRanks!(integs, world, CHANNEL_CASE.tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs)
end

caseC24() = [channelCase("C24-serial", 1, serialExec),
             channelCase("C24-threads", 1, threadedExec; sameAs = "C24-serial"),
             channelCase("C24-ranks", 2, serialExec; sameAs = "C24-serial")]

# ----------------------------------------------------------------- C25 ------
# taylor_green_3D with a model: the finite-difference space at order 6 with the
# dynamic Smagorinsky model, its coefficient from the test filter once a step,
# on a periodic 24^3 box; the one-rank piece, threaded and on two ranks.

function taylorGreenModel(name, nR, execFor; sameAs = "", tEnd = 0.3)
  fluid   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1 / 1600), Pr = 0.71,
                               subgrid = Oblique.DynamicSmagorinsky())
  physics = Oblique.NavierStokes(dim = 3, thermo = Oblique.IdealGas(Cp = 3.5, gamma = 1.4), transport = fluid)
  problem = Oblique.Problem(physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  scheme  = Oblique.SSPRK3()
  dec = Oblique.CartesianDecomposition([24, 24, 24], [0.0, 0.0, 0.0], [2pi, 2pi, 2pi]; nRanks = nR,
                                   procs = (nR, 1, 1), periodic = (true, true, true),
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  hook, log = hookRecorder(maxPressure, tEnd / 3)
  integs = [caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 2.0, endPolicy = Oblique.LandOnEnd());
                    ws = Oblique.Workspace(250 * max(grid.nCells, grid.nFaces)), exec = execFor(), hook = hook)
            for grid in grids]
  p0 = 1 / (1.4 * 0.01)
  for r in eachindex(grids), c = 1:grids[r].nCells
    x, y, z = Oblique.cellCentroid(grids[r], c)
    p = p0 + (cos(2x) + cos(2y)) * (cos(2z) + 2) / 16
    Oblique.setConservedFromPrimitive!(physics, integs[r].U, c, p / p0,
                                   [sin(x) * cos(y) * cos(z), -cos(x) * sin(y) * cos(z), 0.0], p0, Float64[])
  end
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
  t = solveRanks!(integs, world, tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs)
end

# ----------------------------------------------------------------- C26 ------
# cylinder_incompressible_2D's shedding cut short: C21's coarse blocks ending
# eight diameters past the body at a convective outlet whose pressure is free,
# so the outflow is balanced against the inlet's in the order of the faces'
# keys. From rest, the outlet's faces having no speed of their own at first,
# with a dye from the inlet. Jacobi for both solves at fixed sweeps, so the
# threaded run and two ranks are the serial run.

const SHORT_CYLINDER_DOWN = [(3.25, 6, 1.0), (4.0, 4, 1.0)]

function shortCylinder(name, nR, execFor; sameAs = "")
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 100,
                                           passiveScalars = 1, diffusivity = 1.0e-3)
  space   = Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                   faceGradient = Oblique.Corrected())
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  outlet  = Oblique.ConvectiveOutlet()
  inflow  = Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [1.0])
  whole   = cylinderBlocks(down = SHORT_CYLINDER_DOWN, outlet = outlet)
  conditionsOfCylinder!(whole; outlet = outlet, inflow = inflow)
  grids, world = nR == 1 ? ([whole], nothing) :
                 Oblique.loopbackUnstructGrids(whole, Oblique.bisectionPartition(whole, nR);
                                           haloDepth = Oblique.haloDepth(problem, scheme))
  nR == 1 || foreach(g -> conditionsOfCylinder!(g; outlet = outlet, inflow = inflow), grids)
  hook, log = hookRecorder(maxFirst, 0.125)
  control = Oblique.StepControl(cfl = 1.0, maxStep = 0.05, endPolicy = Oblique.LandOnEnd())
  integs = [caseRun(problem, scheme, g, control; ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
                    exec = execFor(), hook = hook) for g in grids]
  foreach(integ -> fill!(integ.U, 0.0), integs)
  if nR == 1
    Oblique.sync!(integs[1])
    t = Oblique.solve!(integs[1], 0.5)
  else
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
    end
    t = solveRanks!(integs, world, 0.5)
  end
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  out  = zeros(length(integs))
  for (r, integ) in enumerate(integs)
    g, phi = integ.grid, integ.data.cache.flux
    grp = g.boundaryGroup[:right]
    out[r] = sum((Oblique.LCell(g, grp.bface[i]) == grp.bcell[i] ? phi[grp.bface[i]] : -phi[grp.bface[i]])
                 for i = 1:grp.nf if Oblique.isOwned(g, grp.bcell[i]); init = 0.0)
  end
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs,
                    checks = ["the outflow is the inflow" => abs(sum(out) / 64 - 1) < 1e-12])
end

caseC26() = [shortCylinder("C26-serial", 1, serialExec),
             shortCylinder("C26-threads", 1, threadedExec; sameAs = "C26-serial"),
             shortCylinder("C26-ranks", 2, serialExec; sameAs = "C26-serial")]

caseC25() = [taylorGreenModel("C25-serial", 1, serialExec),
             taylorGreenModel("C25-threads", 1, threadedExec; sameAs = "C25-serial"),
             taylorGreenModel("C25-ranks", 2, serialExec; sameAs = "C25-serial")]


# ----------------------------------------------------------------- C27 ------
# A reactor box: hydrogen and air on Li et al.'s mechanism in a closed box of
# slip walls, a hot kernel off its centre, the frozen mixture's flux under HLLC
# on the primitive variables and the kinetics split around SSPRK3 by Strang's
# splitting, each cell's chemistry by Rodas5P. Threaded, on two ranks, under
# CheckedExec and continued from a restart halfway equal to the serial run,
# and once under alpha-QSS. The box conserves its mass and energy to
# round-off, and its elements to round-off under Rodas5P and to its tolerance
# under alpha-QSS, which keeps no linear invariant of its own; each cell's last
# substep, the split step's state, is a number.

const REACTOR_BOX = (N = [20, 16], x1 = [1.0e-2, 0.8e-2], T = 1100.0, Tk = 1800.0, r = 2.0e-3,
                     centre = (0.42e-2, 0.45e-2), P = 101325.0, tEnd = 3.0e-6, halfSteps = 12)

chemistryMechanism(name) = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", name, name * ".yaml"))

function reactorBoxProblem(mech)
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars())
  return Oblique.Problem(physics, space)
end

function reactorBoxWalls!(grid)
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  return grid
end

function reactorBoxState!(grid, physics, U, mech)
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  R = Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y)))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    rr = (x - REACTOR_BOX.centre[1])^2 + (y - REACTOR_BOX.centre[2])^2
    T = REACTOR_BOX.T + (REACTOR_BOX.Tk - REACTOR_BOX.T) * exp(-rr / REACTOR_BOX.r^2)
    Oblique.setConservedFromPrimitive!(physics, U, c, REACTOR_BOX.P / (R * T), [0.0, 0.0], T, Y)
  end
end

reactorBoxRun(problem, scheme, grid, ex) =
  caseRun(problem, scheme, grid, Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd());
          ws = arena(800 * max(grid.nCells, grid.nFaces), ex), exec = ex)

# Each owned cell's last substep under its key, the split step's state.
function substepRows(grid, integ)
  cells = Oblique.restartOrder(grid)
  h = Array(integ.data.cache.substep)
  return [Oblique.domainCellId(grid, c) for c in cells], h[cells]
end

function substepSum(parts)
  keys = reduce(vcat, first.(parts))
  h = reduce(vcat, last.(parts))
  s = 0.0
  for i in sortperm(keys)
    s += h[i]
  end
  return s
end

# The mass, the energy and each element's moles in the merged rows, in key order.
function reactorBoxInventory(rows, physics, mech)
  _, U, vol = rows
  L = Oblique.layout(physics)
  W = mech.molarMass
  inventory = zeros(2 + size(mech.atoms, 2))
  for i in eachindex(vol)
    inventory[1] += U[i, L.irho] * vol[i]
    inventory[2] += U[i, L.irhoEt] * vol[i]
    for k in eachindex(W), e in axes(mech.atoms, 2)
      inventory[2 + e] += U[i, L.irhoY[k]] / W[k] * mech.atoms[k, e] * vol[i]
    end
  end
  return inventory
end

function reactorBox(name, nR, execFor; integrator = Oblique.Rodas5P(), elementTol = 1e-13, sameAs = "")
  mech = chemistryMechanism("li2003")
  problem = reactorBoxProblem(mech)
  physics = problem.physics
  scheme = Oblique.Strang(Oblique.SSPRK3(); integrator = integrator)
  dec = Oblique.CartesianDecomposition(REACTOR_BOX.N, [0.0, 0.0], REACTOR_BOX.x1; nRanks = nR,
                                   procs = (nR, 1), haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  foreach(reactorBoxWalls!, grids)
  ex = execFor()
  integs = [reactorBoxRun(problem, scheme, g, ex) for g in grids]
  foreach(r -> reactorBoxState!(grids[r], physics, integs[r].U, mech), eachindex(grids))
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
  before = reactorBoxInventory(mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)]),
                               physics, mech)
  t = solveRanks!(integs, world, REACTOR_BOX.tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  after = reactorBoxInventory(rows, physics, mech)
  kept(i, tol) = abs(after[i] - before[i]) <= tol * abs(before[i])
  return makeResult(name, rows, t, integs[1].step; sameAs = sameAs,
                    numbers = ["substeps" => substepSum([substepRows(grids[r], integs[r]) for r in eachindex(grids)])],
                    checks = ["mass and energy kept" => kept(1, 1e-13) && kept(2, 1e-13),
                              "each element kept" => all(kept(i, elementTol) for i = 3:length(before)),
                              backendChecks(ex)...])
end

# The box stopped after half its steps, written, rebuilt, read back with each
# cell's last substep and continued: the uninterrupted run.
function reactorBoxContinued(name; sameAs = "")
  mech = chemistryMechanism("li2003")
  problem = reactorBoxProblem(mech)
  physics = problem.physics
  scheme = Oblique.Strang(Oblique.SSPRK3())
  box() = reactorBoxWalls!(Oblique.CartesianGrid(REACTOR_BOX.N, [0.0, 0.0], REACTOR_BOX.x1))
  dir = mktempdir()
  try
    grid = box()
    half = reactorBoxRun(problem, scheme, grid, Oblique.SerialExec())
    reactorBoxState!(grid, physics, half.U, mech)
    Oblique.sync!(half)
    for _ = 1:REACTOR_BOX.halfSteps
      Oblique.step!(half, REACTOR_BOX.tEnd)
    end
    Oblique.writeRestart(half, dir)
    grid2 = box()
    integ = reactorBoxRun(problem, scheme, grid2, Oblique.SerialExec())
    Oblique.readRestart!(integ, dir, half.step)
    t = Oblique.solve!(integ, REACTOR_BOX.tEnd)
    return makeResult(name, ownedRows(grid2, integ.U), t, integ.step; sameAs = sameAs,
                      numbers = ["substeps" => substepSum([substepRows(grid2, integ)])])
  finally
    rm(dir; recursive = true, force = true)
  end
end

caseC27() = [reactorBox("C27-serial", 1, serialExec),
             reactorBox("C27-threads", 1, threadedExec; sameAs = "C27-serial"),
             reactorBox("C27-ranks", 2, serialExec; sameAs = "C27-serial"),
             reactorBox("C27-checked", 1, checkedExec; sameAs = "C27-serial"),
             reactorBoxContinued("C27-continued"; sameAs = "C27-serial"),
             reactorBox("C27-alphaqss", 1, serialExec; integrator = Oblique.AlphaQSS(), elementTol = 1e-3)]

# ----------------------------------------------------------------- C28 ------
# premixed_flame_1D, a few steps: the stoichiometric hydrogen flame on Li et
# al.'s mechanism from Cantera's profile, standing in a stream between a stiff
# NonReflectingInlet and a NonReflectingOutlet in a tube 4 mm long, with
# Wilke's viscosity, Mathur, Tondon and Saxena's conductivity and the species'
# mixture-averaged diffusion, the kinetics split around SSPRK3 by Strang's
# splitting with Rodas5P. At order 6 under KEEP's flux, threaded and on two
# ranks equal to the serial run; and on the finite volumes with the light
# species' Soret effect.

const FLAME_TUBE = (len = 4.0e-3, h = 2.0e-5, xf = 1.0e-3, P = 101325.0, tEnd = 4.0e-7)

function cantera1DFlame(name)
  x, u, T, Y = Float64[], Float64[], Float64[], Vector{Float64}[]
  species, speed = String[], NaN
  for line in eachline(joinpath(@__DIR__, "..", "data", "cantera", "flames", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      species = String.(t[2:end])
    elseif t[1] == "speeds"
      speed = parse(Float64, t[end])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(x, v[1]); push!(u, v[2]); push!(T, v[3]); push!(Y, v[4:end])
    end
  end
  return (species = species, speed = speed, x = x, T = T, Y = Y)
end

function profileAt(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  return vs[i] + (x - xs[i]) / (xs[i + 1] - xs[i]) * (vs[i + 1] - vs[i])
end

function hydrogenFlameProblem(mech, space; soret = false)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  species = soret ? Oblique.MixtureAveraged(fits; soret = Oblique.ThermalDiffusionRatios(mech)) : Oblique.MixtureAveraged(fits)
  physics = Oblique.NavierStokes(dim = 1, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech),
                             transport = Oblique.CompositeTransport(fluid, species))
  sp = space === :fd6 ? Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()) :
       Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                        gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected(),
                        reconstructVars = Oblique.PrimitiveVars())
  return Oblique.Problem(physics, sp)
end

maxTemperature(integ) = Oblique.reduceMax(integ.grid, integ.V, Oblique.layout(integ.physics).iT)

function hydrogenFlame(name, nR, execFor; space = :fd6, soret = false, sameAs = "")
  mech = chemistryMechanism("li2003")
  ref = cantera1DFlame("li2003_phi1")
  ref.species == mech.species || error("the flame's species are not the mechanism's")
  problem = hydrogenFlameProblem(mech, space; soret = soret)
  physics = problem.physics
  gas = physics.thermo
  N = length(mech.species)
  scheme = Oblique.Strang(Oblique.SSPRK3())
  len = FLAME_TUBE.len
  dec = Oblique.CartesianDecomposition([round(Int, len / FLAME_TUBE.h)], [0.0], [len]; nRanks = nR,
                                   procs = (nR,), haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  Yu = ref.Y[1]
  for g in grids
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [ref.speed], temperature = ref.T[1], Y = Yu,
                                                length = len, sigma = 40.0))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = FLAME_TUBE.P, length = len))
  end
  hook, log = hookRecorder(maxTemperature, FLAME_TUBE.tEnd / 4)
  ex = execFor()
  integs = [caseRun(problem, scheme, g, Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd());
                    ws = arena((200 + 40 * N) * max(g.nCells, g.nFaces), ex), exec = ex, hook = hook)
            for g in grids]
  rhoU = FLAME_TUBE.P / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Yu))) * ref.T[1])
  Tmid = (ref.T[1] + ref.T[end]) / 2
  shift = FLAME_TUBE.xf - ref.x[findfirst(>(Tmid), ref.T)]
  for (g, integ) in zip(grids, integs), c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)[1] - shift
    T = profileAt(ref.x, ref.T, x)
    Y = [profileAt(ref.x, getindex.(ref.Y, j), x) for j = 1:N]
    Y ./= sum(Y)
    rho = FLAME_TUBE.P / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [rhoU * ref.speed / rho], T, Y)
  end
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
  t = solveRanks!(integs, world, FLAME_TUBE.tEnd)
  rows = mergeRows([ownedRows(grids[r], integs[r].U) for r in eachindex(grids)])
  return makeResult(name, rows, t, integs[1].step; hooks = hookMatrix(log), sameAs = sameAs,
                    numbers = ["substeps" => substepSum([substepRows(grids[r], integs[r]) for r in eachindex(grids)])])
end

caseC28() = [hydrogenFlame("C28-serial", 1, serialExec),
             hydrogenFlame("C28-threads", 1, threadedExec; sameAs = "C28-serial"),
             hydrogenFlame("C28-ranks", 2, serialExec; sameAs = "C28-serial"),
             hydrogenFlame("C28-volumes-soret", 1, serialExec; space = :volumes, soret = true)]


const CASES = [
  "C1"  => caseC1,  "C2"  => caseC2,  "C3"  => caseC3,  "C4"  => caseC4,
  "C5"  => caseC5,  "C6"  => caseC6,  "C7"  => caseC7,  "C8"  => caseC8,
  "C9"  => caseC9,  "C10" => caseC10, "C11" => caseC11, "C12" => caseC12,
  "C13" => caseC13, "C14" => caseC14, "C15" => caseC15, "C16" => caseC16,
  "C17" => caseC17, "C18" => caseC18, "C19" => caseC19, "C20" => caseC20,
  "C21" => caseC21, "C22" => caseC22, "C23" => caseC23, "C24" => caseC24,
  "C25" => caseC25, "C26" => caseC26, "C27" => caseC27, "C28" => caseC28]

function selectCases(args)
  isempty(args) && return CASES
  known = first.(CASES)
  for a in args
    a in known || error("unknown case '", a, "'. The cases are ", join(known, ", "), ".")
  end
  return [c for c in CASES if first(c) in args]
end

# ---------------------------------------------------------- the files ------

referenceDir() = joinpath(@__DIR__, "data")
referencePath(name) = joinpath(referenceDir(), name * ".obq")

_fmt(x::Real) = @sprintf("%.17g", Float64(x))

function writeReference(res::CaseResult)
  lines = ["case = " * res.name, "time = " * _fmt(res.time), "step = " * string(res.step),
           "cells = " * string(length(res.keys)), "variables = " * string(size(res.U, 2))]
  for (k, v) in res.numbers
    push!(lines, "number." * k * " = " * _fmt(v))
  end
  w = Oblique.createRestartFile(referencePath(res.name))
  try
    Oblique.writeSection!(w, "info", Vector{UInt8}(codeunits(join(lines, "\n") * "\n")))
    Oblique.writeSection!(w, "key", res.keys)
    Oblique.writeSection!(w, "state", Float64, 1:length(res.keys), size(res.U, 2),
                      (i, k) -> res.U[i, k])
    Oblique.writeSection!(w, "volume", res.volume)
    Oblique.writeSection!(w, "hooks", Float64, 1:size(res.hooks, 1), 2,
                      (i, k) -> res.hooks[i, k])
  catch
    close(w.fid)
    rethrow()
  end
  Oblique.closeRestartFile!(w)
  return
end

function readReference(name)
  Oblique.openRestartFile(referencePath(name)) do f
    numbers = Pair{String,Float64}[]
    for k in f.infoOrder
      startswith(k, "number.") &&
        push!(numbers, k[length("number.")+1:end] => parse(Float64, f.info[k]))
    end
    hooks = Oblique.readRecords(f, "hooks")
    return CaseResult(Oblique.restartInfo(f, "case"), Oblique.readSection(f, "key"),
                      Matrix(transpose(Oblique.readRecords(f, "state"))),
                      Oblique.readSection(f, "volume"), Oblique.restartFloat(f, "time"),
                      Oblique.restartInt(f, "step"), Matrix(transpose(hooks)), numbers,
                      "", "", Pair{String,Bool}[])
  end
end

# ------------------------------------------------------- the comparison ------

# Every difference between a result and a reference, as readable lines; empty
# when they agree. 'tol' is relative to each column's largest magnitude, and
# zero means bit for bit.
function differences(res::CaseResult, ref::CaseResult; tol = 0.0, numbers = true)
  out = String[]
  same(a, b, scale) = tol == 0 ? a === b : abs(a - b) <= tol * max(scale, floatmin())
  if res.keys != ref.keys
    push!(out, "the cells differ: " * string(length(res.keys)) * " against " *
               string(length(ref.keys)) * " in the reference")
    return out
  end
  size(res.U) == size(ref.U) ||
    return push!(out, "the state has " * string(size(res.U, 2)) * " variables against " *
                      string(size(ref.U, 2)))
  res.step == ref.step ||
    push!(out, "step " * string(res.step) * " against " * string(ref.step))
  same(res.time, ref.time, abs(ref.time)) ||
    push!(out, "time " * _fmt(res.time) * " against " * _fmt(ref.time))
  for k = 1:size(ref.U, 2)
    scale = maximum(abs, view(ref.U, :, k); init = 0.0)
    bad   = [i for i = 1:size(ref.U, 1) if !same(res.U[i, k], ref.U[i, k], scale)]
    isempty(bad) && continue
    worst = argmax(i -> abs(res.U[i, k] - ref.U[i, k]), bad)
    push!(out, "variable " * string(k) * ": " * string(length(bad)) * " cells differ, the " *
               "most at key " * string(res.keys[worst]) * " (" * _fmt(res.U[worst, k]) *
               " against " * _fmt(ref.U[worst, k]) * ", relative " *
               _fmt(abs(res.U[worst, k] - ref.U[worst, k]) / max(scale, floatmin())) * ")")
  end
  bad = [i for i in eachindex(ref.volume) if !same(res.volume[i], ref.volume[i], ref.volume[i])]
  isempty(bad) || push!(out, string(length(bad)) * " cell volumes differ")
  if size(res.hooks) != size(ref.hooks)
    push!(out, "the output hook ran " * string(size(res.hooks, 1)) * " times against " *
               string(size(ref.hooks, 1)))
  else
    for i = 1:size(ref.hooks, 1), k = 1:2
      same(res.hooks[i, k], ref.hooks[i, k], abs(ref.hooks[i, k])) ||
        push!(out, "output hook call " * string(i) * ": " * _fmt(res.hooks[i, k]) *
                   " against " * _fmt(ref.hooks[i, k]))
    end
  end
  if numbers
    got = Dict(res.numbers)
    for (k, v) in ref.numbers
      haskey(got, k) || (push!(out, "no number '" * k * "'"); continue)
      same(got[k], v, abs(v)) ||
        push!(out, "'" * k * "' is " * _fmt(got[k]) * " against " * _fmt(v))
    end
  end
  return out
end
