# Fields and statistics

```@meta
CurrentModule = Oblique
```

What a run evaluates for diagnostics, plots or time averages is a **field**: an
immutable type with a name, a width (`1` for a scalar, `dim` for a vector, or
more for a tensor) and an evaluation rule on the run's execution backend.
Fields run in the run's storage (device memory on a GPU) and refuse any physics
that cannot evaluate them by name.

## Predefined and user-defined fields

| Field | Meaning | Width | Needs |
|-------|---------|-------|-------|
| `DensityField()` | fluid density $\rho$ | 1 | cell `U` |
| `VelocityField()` | velocity vector $\mathbf{u}$ | `dim` | cell `U` |
| `PressureField()` | pressure $p$ ($p_{\text{rgh}}$ under Boussinesq) | 1 | cell `U` |
| `TemperatureField()` | temperature $T$ | 1 | cell `U` |
| `MassFractionField(mech, "OH")` / `MassFractionField(k)` | species mass fraction $Y_k$ | 1 | cell `U` |
| `MachField()` | local Mach number $\|\mathbf{u}\|/c$ | 1 | cell `U` |
| `ConservedField(k)` | column `k` of `U` | 1 | cell `U` |
| `PrimitiveField(k)` | column `k` of the cell's primitives | 1 | cell `U` |
| `CellField(name, f; width = 1)` | user function `f(u, v)` of a cell's conserved and primitive `SmallVec`s | `width` | cell `U` |
| `EddyViscosityField()` | dynamic subgrid eddy viscosity $\mu_t$ | 1 | synced state |
| `GradientField(f)` | spatial gradient $\nabla f$ by the run's gradient scheme | `width(f) * dim` | synced state (unless `f` is a statistic) |
| `VorticityField()` | vorticity $\nabla \times \mathbf{u}$ | 1 (2D), 3 (3D) | synced state |
| `QCriterionField()` | Q-criterion $\tfrac{1}{2}(\|\boldsymbol{\Omega}\|^2 - \|\mathbf{S}\|^2)$ | 1 | synced state |
| `DilatationField()` | velocity divergence $\nabla \cdot \mathbf{u}$ | 1 | synced state |

Pointwise fields compute primitives from each owned cell's own `U` through the
physics's `primitives` rather than reading `V`, so they require no halo
exchange or sync after a step. A `CellField` runs on a device whenever its
closure `f` is `isbits` and device-compilable:

```julia
L  = Oblique.layout(physics)
ke = Oblique.CellField("KineticEnergy", (u, v) -> v[L.iu2] / 2)
rho = Oblique.evaluateField(integ, Oblique.DensityField())      # host Vector (nCells)
vel = Oblique.evaluateField(integ, Oblique.VelocityField())     # host Matrix (nCells, dim)
```

`evaluateField(integ, field)` evaluates `field` into the run's arena on
`integ.exec`, copies only that field once to the host (zero outside owned
cells), and releases the arena.

A species is named through the mechanism it belongs to,
`MassFractionField(mech, "OH")`, which finds its index when the field is built;
a run whose gas is not that mechanism's `IdealGasMixture` refuses the field.
`MassFractionField(k)` is the `k`-th composition scalar of any gas that carries
them.

## Plotting fields with `outputVTK`

```julia
output(integ, n) = Oblique.outputVTK(integ, n, "out",
  [Oblique.DensityField(), Oblique.PressureField(), Oblique.TemperatureField(),
   Oblique.VelocityField(), Oblique.VorticityField()])
```

`outputVTK(integ, n, dir, fields; ...)` evaluates every field into one arena
buffer on the backend and copies only those columns once to the host before
writing VTK XML. Scalar fields become scalar cell arrays, vector fields become
3-component VTK vectors, and tensor or covariance fields are written as named
scalar components. Each array is named for its field; an entry
`name => field` names it otherwise, for instance with its unit:

```julia
Oblique.outputVTK(integ, n, "out", ["Pressure[Pa]" => Oblique.PressureField(),
                                    "Velocity[m/s]" => Oblique.VelocityField()])
```

## Running averages and statistic fields

```julia
avg = Oblique.RunningAverage(
  [Oblique.DensityField(), Oblique.VelocityField(), Oblique.PressureField()];
  products = [(Oblique.VelocityField(), Oblique.VelocityField()),
              (Oblique.DensityField(), Oblique.VelocityField())],
  start = 20.0, every = 10, dir = "out", interval = 500)
```

Pass `avg` in `callbacks` to `init`. `RunningAverage` samples the first state
at or after `start` and then every step whose number is a multiple of `every`,
and integrates each field and product over time by the trapezoidal rule in
`Float64` in the run's own storage; nothing is copied to the host during
stepping. The average ends at the last state sampled, so up to `every - 1`
steps at the end of a solve are not in it. Integer entries remain shorthand for
`ConservedField(k)`.

For a product `(a, b)` of two multi-component fields, every component pair
`(a_i, b_j)` is accumulated; for a field paired with itself `(a, a)`, only the
upper triangle `i <= j` is stored (3 components in 2D, 6 in 3D).

With `dir`, `RunningAverage` writes `average<step>.obq` beside restart files,
recording its fields' names; `readAverage!(avg, integ, dir, step)` restores it
for a continuation and refuses a file whose fields differ, by name. A regrid
under a `RunningAverage` is refused.

Statistics are fields formed from `avg`'s sums on the backend:

- `MeanField(avg, f)`: time average $\langle f \rangle$.
- `ProductMeanField(avg, f, g)`: time average of a product
  $\langle f g \rangle$ (requires `(f, g)` or `(g, f)` in `products`; upper
  triangle when `f == g`).
- `RMSField(avg, f)`: root-mean-square fluctuation
  $\sqrt{\langle f^2 \rangle - \langle f \rangle^2}$ (requires `(f, f)` in
  `products`).
- `CovarianceField(avg, f, g)`: covariance
  $\langle f g \rangle - \langle f \rangle \langle g \rangle$ (requires `(f, g)`
  or `(g, f)` in `products`; upper triangle when `f == g`).
- `FavreMeanField(avg, f)`: density-weighted mean
  $\langle \rho f \rangle / \langle \rho \rangle$ (requires `DensityField()`
  in `fields` and `(DensityField(), f)` in `products`).

Because statistics are `Field`s, they pass directly to `evaluateField` and
`outputVTK`:

```julia
Oblique.outputVTK(integ, 0, "outStats",
  [Oblique.MeanField(avg, Oblique.VelocityField()),
   Oblique.RMSField(avg, Oblique.VelocityField()),
   Oblique.CovarianceField(avg, Oblique.VelocityField(), Oblique.VelocityField()),
   Oblique.FavreMeanField(avg, Oblique.VelocityField())])
```

## Gradients of means and means of gradients

`GradientField` composes with `RunningAverage` in either order:

- **Gradient of a mean**, `GradientField(MeanField(avg, f))`: evaluated after
  the run (or at output) from `avg`'s accumulated sums after exchanging the
  mean's halo, with zero extra work during time stepping.
- **Mean of a gradient**, `MeanField(avg, GradientField(f))`: requires
  `GradientField(f)` in `avg`'s `fields` (and `(GradientField(f), GradientField(f))`
  in `products` for dissipation-like terms). Because a gradient reads
  neighbours, a `RunningAverage` holding one syncs the run before each sample;
  set `every = k` to amortise that sync over `k` steps.
