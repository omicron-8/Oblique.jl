# Examples

Each file is a complete driver: it loads `Oblique`, builds a problem, a
grid and a run, and prints what it measures. Its header describes the case, the
answer it is checked against and the table it reproduces. Run one from the
repository root:

```sh
julia --project=. examples/shock_tube_1D.jl
```

or from this folder with `julia --project=.. shock_tube_1D.jl`.

The documentation's page *The examples*, `docs/src/getting-started/examples.md`,
lists them in a reading order, with what each shows and is checked against, how
long it runs, and how to run the resolution studies, the threaded, decomposed
and device runs, and the restart.
