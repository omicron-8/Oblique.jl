# Record failures inside per-cell loops.

# Per-cell loops record failures instead of raising. A local exception can hang
# MPI peers, escape a worker task, or fail to compile on a GPU.
@enum FailureCode NO_FAILURE NEGATIVE_PRESSURE NEGATIVE_DENSITY NONFINITE_STATE SINGULAR_GRADIENT SOLVER_BREAKDOWN SOLVER_NOT_CONVERGED CHEMISTRY_NOT_INTEGRATED

struct SolverFailure
  code  :: FailureCode
  cell  :: Int64      # the failing cell; for the solver codes, the iteration
  value :: Float64    # the offending value; for the solver codes, the residual
  count :: Int64      # how many cells failed, not just the first
end

SolverFailure() = SolverFailure(NO_FAILURE, 0, 0.0, 0)
SolverFailure(code::FailureCode, cell::Integer, value::Real) =
  SolverFailure(code, Int64(cell), failureValue(value), 1)

# The record's value is Float64 whatever the state's type. The conversion is kept
# out of line, so a loop body on a Float32 state widens nothing; the record itself
# is built inline, which keeps it in registers in the loop that carries it.
@noinline failureValue(value::Real) = Float64(value)

@inline succeeded(f::SolverFailure) = f.code === NO_FAILURE

# Keep the earliest failure and count the rest. The result is order-independent
# but which cell is reported, and that is taken by lowest index so the report is
# the same however the loop was split.
@inline function recordFailure(f::SolverFailure, code::FailureCode, cell::Integer, value::Real)
  succeeded(f) && return SolverFailure(code, cell, value)
  return cell < f.cell ? SolverFailure(code, Int64(cell), failureValue(value), f.count + 1) :
                         SolverFailure(f.code, f.cell, f.value, f.count + 1)
end

# Combine failure records from two parts of a loop.
@inline function mergeFailure(a::SolverFailure, b::SolverFailure)
  succeeded(a) && return b
  succeeded(b) && return a
  n = a.count + b.count
  return a.cell <= b.cell ? SolverFailure(a.code, a.cell, a.value, n) :
                            SolverFailure(b.code, b.cell, b.value, n)
end

# A square root that is NaN for a negative argument, as a device's is, where
# the host's raises: a state a stage drives to a negative pressure then reaches
# the step's collective check as a non-finite value on every rank, where an
# exception would have left the rank holding the cell alone.
@inline sqrtOrNaN(x) = x < zero(x) ? oftype(x, NaN) : sqrt(x)

function checkTimeStep(dt, what::AbstractString)
  isfinite(dt) && dt > 0 ||
    error("the ", what, " produced a time step of ", dt, ", which cannot advance ",
          "a solution. A NaN or Inf here means the state it was computed from is ",
          "already invalid; a zero or negative one means the CFL/Fourier number ",
          "or the mesh is.")
  return dt
end

function describeFailure(f::SolverFailure)
  f.code === NEGATIVE_PRESSURE &&
    return "negative pressure ($(f.value)) in cell $(f.cell)"
  f.code === NEGATIVE_DENSITY &&
    return "negative density ($(f.value)) in cell $(f.cell)"
  f.code === NONFINITE_STATE &&
    return "non-finite value ($(f.value)) in cell $(f.cell)"
  f.code === SINGULAR_GRADIENT &&
    return "least-squares gradient system is singular at cell $(f.cell): " *
           "the stencil does not span enough independent directions"
  f.code === SOLVER_BREAKDOWN && !isfinite(f.value) &&
    return "the linear solver has a non-finite residual ($(f.value)) at " *
           "iteration $(f.cell): the operator, the right-hand side or the " *
           "initial guess already holds a NaN or an Inf"
  f.code === SOLVER_BREAKDOWN &&
    return "the linear solver broke down at iteration $(f.cell) (residual $(f.value))"
  f.code === SOLVER_NOT_CONVERGED &&
    return "the linear solver did not converge in $(f.cell) iterations " *
           "(residual $(f.value))"
  f.code === CHEMISTRY_NOT_INTEGRATED && f.value == 1 &&
    return "cell $(f.cell)'s chemistry took more substeps than its integrator's 'maxSteps'"
  f.code === CHEMISTRY_NOT_INTEGRATED &&
    return "cell $(f.cell)'s chemistry asked for a substep lost in the time's round-off"
  return "no failure"
end
