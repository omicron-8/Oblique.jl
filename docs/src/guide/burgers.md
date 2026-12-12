# Burgers' equation

```@meta
CurrentModule = Oblique
```

## The scalar equation

```julia
physics = Oblique.Burgers(; direction)
space   = Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
```

`Burgers(direction = b)` is `du/dt + div(b u²/2) = 0` for a fixed direction
`b`: the inviscid Burgers equation along `b`. `U` has one column. Its flux is
`GodunovFlux()`, the exact Riemann flux, or `RusanovFlux()` or
`CentralUpwindFlux()`; it runs under every reconstruction and explicit scheme,
on every mesh, through a regrid, on a cut mesh, decomposed and on a device.

It is there as the worked example of adding a physics.
`src/physics/burgersEq.jl` states the variables, the flux and its wave speed,
the time step and the restart signature, and nothing else; everything from the
meshes to the backends is shared code. What a physics states is declared in
`src/space/equationInterface.jl`, and [Adding a physics](../developer/adding-a-physics.md)
goes through it.
`burgers_2D.jl` runs it on every mesh kind against the exact entropy solution.

## Burgers turbulence

```julia
physics = Oblique.VectorBurgers(; dim)
space   = Oblique.FiniteVolume(flux = Oblique.RusanovFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
```

`VectorBurgers(dim = D)` is `du/dt + (u . grad) u = 0` for a velocity that is a
gradient, which makes each component a conservation law with the flux `|u|²/2`
along its own axis; a velocity that starts as a gradient stays one. `U` has
`dim` columns, the velocity `layout(physics).iu`. Its flux is `RusanovFlux()`.
`CentralUpwindFlux()` runs too, but leaves standing the curl the shocks deposit,
and stops converging. `burgulence_2D.jl` runs a random potential on a doubly
periodic box against Hopf and Lax's exact solution.
