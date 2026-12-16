# Numerical backend comparison

For the subsequent comparison against `release/v0.2.0`, including the
wall-slice continuation, see [Geometry, equilibrium and transport](physics/README.md).

The [baseline](before) uses `36f4af6`, and the [replacement](after) uses
`91bc93c`. All twelve cases passed on both versions. Across `src/`, the
change removes 1,628 lines and adds 446, for a net reduction of 1,182 lines.

## Reproduction

From the repository root, using the project's Python environment, run

```sh
python benchmarks/run.py build/results
python benchmarks/compare.py benchmarks/before build/results
```

To reproduce the baseline on the same machine without switching branches,
extract its source into a separate directory and put it first on the import path.

```sh
mkdir -p build/original
git archive 36f4af6 src | tar -x -C build/original
PYTHONPATH="$PWD/build/original/src" python benchmarks/run.py build/original-results
```

Each case runs in a fresh process, with one thread for Numba and BLAS, one
untimed warmup and three timed calls. The table gives the median elapsed
seconds, including physical checks for equilibrium, and the process high-water
RSS in MiB, including imports, warmup and any compiled code. Transport timings
exclude loading or solving the input background. Peak RSS includes that setup.
The measurements use macOS arm64, Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1
and Numba 0.68.1. Small differences in these short runs can be machine noise.

In a separate cold process for each version, with an empty Numba cache, the
sum of the `numba:compile` event times was 59.46 s before and 54.00 s after.
The first README solve accounted for 57.69 s and 54.00 s, respectively. Running
`recycled`, `neutral_flow` and `drive` in sequence after that solve triggered
1.78 s of additional compilation on the baseline and none on the replacement.
These single cold runs measure startup overhead separately from the medians.

Each pair reads **before / after**. Krylov counts include both stages of a
transport solve, and JVP counts include every call to the equilibrium Jacobian,
including recycling and residual checks.

| Workload | Seconds | Change | Peak MiB | Newton | Krylov | JVP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Straight neutral | 0.1065 / 0.1059 | −0.5% | 187 / 191 | 0 / 0 | 0 / 0 | 0 / 0 |
| Straight charged | 0.1076 / 0.1052 | −2.3% | 187 / 183 | 0 / 0 | 0 / 0 | 0 / 0 |
| README ripple | 0.5797 / 0.5876 | +1.4% | 261 / 241 | 2 / 2 | 12 / 12 | 14 / 16 |
| Charged wall scalar | 0.8930 / 0.7952 | −11.0% | 288 / 288 | 2 / 2 | 12 / 12 | 14 / 16 |
| Same, recycled | 1.1595 / 0.7792 | −32.8% | 302 / 284 | 2 / 2 | 9 / 13 | 21 / 15 |
| Moving centerline | 1.4883 / 1.4879 | <0.1% | 375 / 374 | 2 / 2 | 12 / 12 | 14 / 16 |
| Near-wall refinement | 5.7151 / 5.5251 | −3.3% | 798 / 772 | 3 / 3 | 17 / 17 | 20 / 23 |
| Large, 343,200 unknowns | 6.3298 / 5.6391 | −10.9% | 757 / 643 | 2 / 2 | 13 / 13 | 15 / 17 |
| Neutral boundary | 0.3793 / 0.0383 | −89.9% | 261 / 237 | — | 8 / 8 | — |
| Charged boundary | 0.0362 / 0.0266 | −26.4% | 166 / 132 | — | 15 / 15 | — |
| Prescribed horizon flux | 0.0105 / 0.0113 | +7.6% | 149 / 116 | — | 23 / 23 | — |
| Applied horizon field | 0.0067 / 0.0066 | −1.5% | 150 / 116 | — | 9 / 9 | — |

The straight strips start at an exact RN solution, so neither constructs a
preconditioner. The refined case has twenty times the README wall amplitude.
The large solve uses 65 Fourier points and shares factors between high modes.
Charged transport uses the bundled `examples/data/wall-slice.npz` checkpoint.

## Accuracy and convergence

The 24 original tests and ten additional cases passed. For the equilibria, the
largest final assembled residual fell from $8.95\times10^{-9}$ to
$3.83\times10^{-10}$. The largest enriched Einstein defects in the bulk and at
the horizon were $2.09\times10^{-4}$ and $2.47\times10^{-4}$ on both versions,
and the largest enriched DeTurck norm was $1.31\times10^{-5}$. The original
acceptance criteria and test tolerances are unchanged. As an additional
continuation check, increasing the upper wall amplitude of the 649,264-unknown
checkpoint from 0.100 to 0.101 on its own mesh took two full Newton steps and
passed the audits, with an assembled residual of $1.10\times10^{-9}$.

The neutral current was 2.49999815832711, and the charged electric and heat
currents were 54210.0817935 and 315892.483333. The largest change in a saved
profile, divided by the original maximum absolute value of that array, was
$2.70\times10^{-13}$. The prescribed flux error was below $2.1\times10^{-15}$
in both runs. The JSON files include component timings, iteration histories,
physical defects and transport diagnostics. The NumPy archives contain the
full profiles compared by [compare.py](compare.py).

## Where the time went

Median milliseconds per call, including the complete RN setup once per solve,
were as follows.

| Case | RN setup | RN application | Residual | JVP |
| --- | ---: | ---: | ---: | ---: |
| Ripple | 150 / 135 | 4.45 / 3.41 | 8.10 / 8.06 | 17.12 / 17.12 |
| Wall scalar | 207 / 188 | 5.94 / 4.68 | 15.19 / 15.41 | 26.02 / 17.69 |
| Refined | 2542 / 2376 | 53.79 / 38.86 | 37.17 / 36.12 | 77.68 / 75.88 |
| Large | 1033 / 932 | 78.47 / 48.88 | 92.54 / 77.82 | 195.3 / 168.8 |

- Native SuperLU solves replaced extracted triangular factors and manual
  permutations. A representative 65-point-grid strip solve took 0.73 ms
  against 1.79 ms previously. For neutral transport, assembling the two
  preconditioners took 25.5 ms against 360 ms, since the sparse Kronecker
  stencils are shared across frequencies. Dense blocks use SciPy LU.
- NumPy products replaced the modal and interface loops. With 65 longitudinal
  points, modal differentiation fell from 2.07 to 1.19 ms and longitudinal
  interpolation from 2.18 to 0.14 ms. Matching on the checkpoint mesh fell
  from 12.2 to 2.85 ms. Direct differentiation remains useful on short grids.
  For a 12 by 22 radial and transverse panel, two dense derivatives took
  0.63 ms at 257 points against 2.51 ms for public FFTs, while at 513 points
  FFTs won by 1.25 to 2.48 ms. The crossover depends on hardware and factors
  of the transform length. Custom FFTs and private SciPy imports are gone.
- SciPy GMRES, LGMRES and CG replaced the Arnoldi, recycling, Givens rotation,
  conjugate gradient and vector kernels. The default solve spends one extra
  JVP per Newton step to check the correction explicitly. In separate trials
  with the old scalar solver, changing only the basis from single to double
  precision left 21 products and roughly 1.16 s unchanged. Disabling its
  recycling reduced that to 19 products in three steps. With the common
  adaptive tolerance, direct two-step trials of GMRES, LGMRES and GCROT
  took 16, 19 and 18 products, counting zero inputs and checks. The retained
  LGMRES path skips zero inputs and counts augmented directions against the
  restart budget. With a one-direction limit, only the inexact option took
  a damped or full step, while the default correctly reported failure.
- Freezing the wall operator reduced the scalar solve from 0.916 s immediately
  before that change to 0.799 s immediately after. A separate regression
  compares both walls against fresh complex factorizations.
- The Numba physics kernels still stream local tensors. On 4,096 RN points,
  the compiled static tensor calculation took 3.80 ms, while the independent
  NumPy geometry calculation alone took 19.78 ms. The latter remains useful
  as an independent horizon check. The RN stencils, modal restriction and
  complex-step split preserve the problem-specific discretization.

The main remaining costs are RN factorization on refined strips and repeated
tensor evaluation. Batched solves for shared high harmonics and the extra
small dense solves in prescribed-flux transport warrant further measurement,
particularly with multiple threads. The observed memory savings concern the
tested restart lengths, since double precision costs more per stored direction
when very long recycled cycles are requested.
