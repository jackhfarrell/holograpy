# Geometry, equilibrium and transport

On the 649,264-unknown continuation, including the four physical audits, the
median elapsed time fell from **13.64 to 10.04 s** on one worker and from
**8.62 to 7.34 s** on four. Both versions took the same number
of Newton steps and Krylov iterations in every case. Most of the saving came from each
Jacobian-vector product, which forms the metric and the harmonic equations
at the same point before moving to the next one.

The comparison uses `release/v0.2.0` at `62fa640` and the source at `98d4226`.
The archived [release, one worker](release-1), [release, four workers](release-4),
[refactor, one worker](refactor-1) and [refactor, four workers](refactor-4)
contain the individual samples, diagnostics, histories and spatial profiles.
The [numerical methods](../../docs/numerics.md) give the equations and conventions.

## Complete calculations

Each pair gives **release → refactor**. The time columns are median seconds
and the memory columns are peak process RSS in MiB. The last column gives
Newton steps, inner Krylov iterations and total Jacobian-vector products
(JVPs), which agreed across all four runs. For transport only the middle
count applies. The nine equilibrium cases together took 15 Newton steps,
96 inner iterations and 124 products on each version, including the
explicit checks of the linear correction.

| Case | Seconds, 1 worker | Seconds, 4 workers | MiB, 1 worker | MiB, 4 workers | Newton / Krylov / JVP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral RN | 0.1059 → 0.0776 | 0.0798 → 0.0629 | 183 → 162 | 192 → 170 | 0 / 0 / 0 |
| Charged RN | 0.1054 → 0.0794 | 0.0793 → 0.0609 | 185 → 163 | 190 → 165 | 0 / 0 / 0 |
| Ripple | 0.5887 → 0.4234 | 0.4012 → 0.3364 | 240 → 210 | 249 → 214 | 2 / 12 / 16 |
| Wall scalar | 0.8055 → 0.6398 | 0.6119 → 0.5599 | 294 → 253 | 298 → 258 | 2 / 12 / 16 |
| Recycled | 0.7968 → 0.6256 | 0.6072 → 0.5515 | 285 → 250 | 295 → 259 | 2 / 13 / 15 |
| Moving center | 1.4917 → 1.1289 | 1.0941 → 0.9440 | 367 → 319 | 374 → 327 | 2 / 12 / 16 |
| Near-wall refinement | 5.5355 → 4.6092 | 4.3451 → 4.0711 | 772 → 692 | 773 → 701 | 3 / 17 / 23 |
| 65 Fourier points | 5.6365 → 3.9663 | 3.4547 → 2.8446 | 644 → 581 | 648 → 606 | 2 / 13 / 17 |
| Wall-slice continuation | 13.6424 → 10.0447 | 8.6208 → 7.3372 | 1520 → 1351 | 1531 → 1351 | 2 / 17 / 21 |
| Neutral boundary | 0.0386 → 0.0387 | 0.0384 → 0.0388 | 241 → 209 | 242 → 211 | — / 8 / — |
| Charged boundary | 0.0264 → 0.0258 | 0.0264 → 0.0254 | 132 → 131 | 133 → 131 | — / 15 / — |
| Prescribed horizon flux | 0.0114 → 0.0109 | 0.0113 → 0.0110 | 116 → 115 | 116 → 114 | — / 23 / — |
| Driven horizon | 0.0067 → 0.0065 | 0.0067 → 0.0065 | 116 → 114 | 117 → 115 | — / 9 / — |

The small half-strip has 34,320 unknowns, the full strip 68,640, the
refined case 155,232 and the 65-point case 343,200. Continuation changes
the wall amplitude in [wall-slice.npz](../../examples/data/wall-slice.npz)
from 0.100 to 0.101, at fixed mesh, $T=0.5$ and $\mu=2.5$.

We used a fresh process per case with one untimed warmup and three timed
calls. The equilibrium timings include validation, while transport timings
exclude obtaining the background. RSS includes imports, any compilation,
setup and warmup. For the single-worker release continuation the table uses
the [warm-cache repeat](release-1/warm-continuation.json), since the
[original run](release-1/continuation.json) compiled during warmup and
retained a 2,058 MiB high-water mark. The original median of 13.98 s is
still the one printed by `compare.py`. Differences of a few tenths of a
millisecond in the transport solves should be interpreted cautiously.

## Compilation, memory and component costs

With an empty cache in each of three one-worker processes, median Numba
compiler time on the first ripple fell from **54.09 to 21.85 s**. Wall
time for that first call, after importing the package, fell from 54.90 to
22.42 s. The Numba event timer recorded no additional compilation for the
subsequent recycled, neutral boundary, driven horizon and moving-center
cases in this sequence. The smaller set of compiled kernels handles the
different wall maps with the same types.

After a checkpoint JVP, the arrays reachable from the equilibrium operator
occupied **46.99 → 34.24 MiB** on one worker and **47.26 → 34.24 MiB** on
four. This counts the grid and borrowed iterate once per backing array,
excluding temporary arrays, native sparse factors and Krylov storage.
The process peaks above include those costs.

The following medians are in **milliseconds per call**, over five batches
after warmup. The checkpoint measurements use the saved fields and a
fixed random direction. Bulk audits include the wall equations, with two
radial rows at a time. Transfer and enriched validation use three extra
orders per patch and $2n_x-1$ Fourier points.

| Operation | 1 worker | 4 workers |
| --- | ---: | ---: |
| Reference and operator construction | 3.162 → 0.210 | 3.847 → 0.214 |
| Differentiate one modal scalar | 1.504 → 1.503 | 1.496 → 1.504 |
| Transfer eight fields | 8.189 → 4.544 | 8.135 → 4.563 |
| Residual | 154.68 → 86.12 | 66.31 → 48.24 |
| Complex-step JVP | 334.73 → 191.48 | 124.20 → 91.21 |
| Bulk audit, native | 263.08 → 199.61 | 149.11 → 127.73 |
| Bulk audit, enriched | 794.75 → 604.18 | 442.76 → 376.94 |
| Stokes variation | 0.191 → 0.188 | 0.190 → 0.182 |
| Scalar stream rows | 0.134 → 0.148 | 0.132 → 0.150 |
| Coupled stream rows | 0.441 → 0.370 | 0.434 → 0.385 |
| Metric and derivatives | 4.284 → 1.322 | 1.621 → 0.410 |
| Physical Einstein, DeTurck and Maxwell tensors | 3.613 → 2.991 | 1.216 → 1.140 |
| Independent NumPy curvature | 19.162 → 18.063 | 18.523 → 18.806 |

The stream kernels use the same sampled checkpoint geometry, with 20
radial intervals, 17 Fourier points and 24 transverse intervals. The scalar
row measures the uncoupled operator on these coefficients. The complete
neutral solve above uses its own neutral background. The last three rows
use 4,096 real planar RN points. The metric now takes pretabulated radial
factors, and the release physical kernel also returned a separate gauge
term. The new kernels expose the following cumulative stages, which overlap
and should not be added. The release fused these operations.

| Point calculation, ms | 1 worker | 4 workers |
| --- | ---: | ---: |
| Mapped reference connection and derivative | 0.753 | 0.242 |
| Inverse metric and physical connection | 0.816 | 0.494 |
| Through inverse and connection derivatives and DeTurck vector | 2.553 | 0.926 |
| Through ordinary Ricci, stress and Maxwell divergence | 2.991 | 1.140 |
| Harmonic reduction with stress and Maxwell divergence | 2.546 | 0.816 |

Inside the Newton solves, median milliseconds per call were as follows.
The two straight RN cases already solve the equations and need no factors.

| Case | Workers | RN setup | RN application | Residual | JVP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ripple | 1 | 135.5 → 127.5 | 3.38 → 3.40 | 8.05 → 4.36 | 17.07 → 9.48 |
| Refined | 1 | 2383 → 2496 | 38.86 → 38.72 | 35.87 → 17.60 | 76.10 → 37.94 |
| 65 Fourier points | 1 | 935 → 881 | 48.83 → 42.56 | 77.83 → 43.27 | 168.37 → 96.20 |
| Continuation | 1 | 3081 → 2936 | 84.53 → 83.02 | 155.17 → 88.69 | 335.44 → 193.73 |
| Ripple | 4 | 136.8 → 123.3 | 3.47 → 3.46 | 3.76 → 2.81 | 7.38 → 5.20 |
| Refined | 4 | 2375 → 2481 | 39.31 → 38.81 | 16.09 → 10.42 | 32.52 → 19.66 |
| 65 Fourier points | 4 | 932 → 874 | 48.85 → 42.69 | 30.60 → 21.01 | 62.91 → 45.03 |
| Continuation | 4 | 3104 → 2916 | 84.69 → 82.71 | 64.62 → 41.78 | 130.18 → 90.22 |

## Accuracy

All thirteen cases passed on both versions with one and four workers, with
the same tolerances. The table shows one-worker maxima over the nine
equilibria, followed by transport observables on the respective backgrounds.

| Quantity | Release | Refactor |
| --- | ---: | ---: |
| Assembled residual | 1.10075e−9 | 1.09862e−9 |
| Native bulk Einstein defect | 2.04040e−4 | 2.04040e−4 |
| Enriched bulk Einstein defect | 2.09358e−4 | 2.09358e−4 |
| Enriched horizon Einstein defect | 2.47398e−4 | 2.47398e−4 |
| Enriched bulk DeTurck norm | 1.30534e−5 | 1.30534e−5 |
| Enriched bulk Maxwell defect | 6.93530e−6 | 6.93530e−6 |
| Enriched wall junction defect | 1.11617e−7 | 1.11617e−7 |
| Enriched insulation defect | 1.02475e−12 | 1.02475e−12 |
| Neutral section current | 2.499998158327111 | 2.499998158327113 |
| Charged section current | 54210.08179350093 | 54210.08179350077 |
| Charged section heat current | 315892.483332906 | 315892.483332905 |
| Prescribed flux error | 2.44e−15 | 3.11e−15 |
| Driven power mismatch | 7.64e−14 | 2.28e−13 |

For each saved array we divided the maximum absolute difference by the
maximum absolute release value. The largest ratios were 3.58e−13 on one
worker and 3.74e−13 on four. As a separate check we ran charged transport
on each newly continued solution, with the same 20 × 17 × 24 transport
resolution. The largest absolute change in any modal coefficient was
1.02e−13. The mean charge density differed by 1.60e−14, and the relative
changes in the Cartesian electric and heat profiles were 1.50e−13 and
1.58e−13. The enriched bulk Einstein defect was 6.051e−5 in both solves.

On a randomly perturbed charged channel, with both a moving centerline
and a wall scalar, the maximum absolute residual difference was 5.14e−13.
The maximum JVP difference was 2.45e−7 on a direction with maximum response
8.07e6, a relative change of 3.03e−14. On the two deformed RN grids the
connections and their derivatives agreed to within 9e−16 in relative
maximum norm.

The 34 release tests grew to 50, which passed with both thread counts.
[Pointwise tests](../../tests/test_geometry.py) differentiate the squared
one-forms independently, compare the connection with the RN pullback, and
contract the full four-dimensional curvature and antisymmetric field strength
on a perturbed metric. A nonzero DeTurck vector tests the sign of the Lie
derivative. [Transport tests](../../tests/test_transport.py) vary the full
quadratic power independently of the packed strain, test symmetry and
positivity, and require at least a fivefold reduction in successive profile
differences at 8, 16 and 32 radial intervals. The suite also exercises
[wall variations, thin patches and complex steps](../../tests/test_numerics.py)
and [full checkpoint continuation](../../tests/test_continuation.py).
All exported signatures agreed, and the release read the new example checkpoint.

## Representation and tradeoffs

- **Metric and curvature.** A static scalar has ten entries, with three
  gradients and six independent Hessian components. Products and exponentials
  now differentiate the ansatz directly, including the imaginary variation.
  This was faster than the hand-differentiated release metric, so there was
  little incentive to introduce symbolic generation or runtime AD dependencies.
  The physical audit differentiates the Christoffels while the Newton operator
  cancels the mixed principal derivatives. Both share the inverse, connection,
  electric stress and divergence. The Euclidean horizon keeps an independent
  NumPy calculation, since the polar plane requires all four coordinates.
- **Reference.** One triangular solve pulls back the five planar Christoffels
  through $Y=C+Hy$ and differentiates the transformation. In the isolated
  [map benchmark](../contractions.py), setup for a width ripple fell from
  0.621 to 0.151 ms on one worker, while evaluating the 4,095 points rose
  from 1.126 to 1.558 ms. For 8,190 points with both width and center modes,
  setup fell from 1.124 to 0.178 ms and evaluation from 3.752 to 3.100 ms.
  Four-worker evaluation took 0.339 → 0.273 and 1.060 → 0.515 ms respectively.
  We removed both polynomial builders, since the complete symmetric solves
  also improved. On the moving grid, the Ricci contraction alone took
  11.175 ms with NumPy einsum, 1.049 ms with full compiled index loops
  and 0.666 ms with the seven static pairs. The corresponding four-worker
  times were 11.143, 0.342 and 0.311 ms.
- **Newton storage.** One operator borrows the iterate, differentiates a
  radial patch at a time and omits bulk rows replaced by matching. The
  audit still evaluates both traces. In a development trial on the checkpoint
  mesh, recomputation took 190.8 ms per JVP. Retaining the first patch
  took 187.2 ms with 14.4 MiB of extra arrays, and retaining every patch
  took 178.7 ms with 49.5 MiB of cached derivatives. We chose recomputation
  to bound storage by the largest patch. Only the wall factors stay frozen
  for the scalar variation.
- **Discretization and strips.** Modal axes start at the first Radau node,
  without a dummy horizon or a second nodal grid. Restriction expands the
  parent polynomial on each child. The sinc ratio for the Dirichlet kernel
  removes a target × source × modes temporary. A 257-to-513 projection took
  77.2 → 1.24 ms in an isolated trial (best of five). Applying a shared
  sparse factor to several right-hand sides reduced strip time on the
  65-point grid from 46.1 to 40.6 ms in a separate trial, consistent with
  the application times in the solves.
- **Transport.** The Stokes operator applies the adjoints of the strain and
  stream maps to the derivative of half the power, in NumPy. The neutral
  stream uses the same flux, divergence and Cartesian map as the charged
  pair. Its separate lift, wall rows and preconditioner preserve small
  variations on nearly uniform streams. The shared scalar row costs about
  14 microseconds more on one worker, with a 0.1 ms change in the full solve.

The largest remaining opportunity is sparse RN setup, particularly on the
refined mesh where it increased by about 5% and takes 2.48 s of the 4.07 s
four-worker solve. Measuring symbolic factor reuse across continuation steps
and the cost of the independent audit would help determine how much more
of the full solve can benefit from parallelism.

## Python source size

The last column includes the subsequent expansion of variable and function
names, which brings the net reduction to 960 lines (16.6%). Counts include
docstrings, comments and blank lines under `src/holograpy`. The timings above
refer to the measured revision `98d4226`.

A four-worker check after renaming reproduced the Newton histories and
physical diagnostics of all nine equilibria exactly. The largest relative
difference from the archived transport profiles was 2.26e−13. With the same
random seed for interpolation on each revision, the charged boundary and
horizon profiles agreed bit for bit. The neutral profile already matched
the archive exactly.

| Responsibility | Release | Measured refactor | With descriptive names |
| --- | ---: | ---: | ---: |
| Metric, map, point equations and static tensors | 1,399 | 659 | 900 |
| Independent tensors, horizon and validation | 476 | 428 | 475 |
| Assembly, Newton, linear iteration and wall scalar | 717 | 547 | 601 |
| RN preconditioner and stencils | 321 | 242 | 256 |
| Spectral grids, transfer and Fourier strip solves | 663 | 504 | 529 |
| Horizon transport | 500 | 365 | 399 |
| Bulk transport and interpolation | 835 | 738 | 778 |
| API, geometry, reference, I/O and planar response | 857 | 855 | 870 |
| **Total** | **5,768** | **4,338** | **4,808** |

## Radial coordinates and boundary transport

We compared `37dd223` with `f16576e` on all thirteen cases, after separating the horizon
and bulk solves and distinguishing the transport coordinate from the physical
radius. With both one and four workers, all nine equilibria reproduced the
Newton histories and physical diagnostics exactly, and every case retained
its iteration counts. The largest relative difference across the saved
transport profiles was 2.24e−13. With the same interpolation seed, all 75
arrays and scalar diagnostics compared across the neutral boundary, charged
boundary and driven horizon calculations agreed exactly.

| Median elapsed time | One worker, before → after | Four workers, before → after |
| --- | ---: | ---: |
| Neutral boundary | 40.81 → 40.28 ms | 40.73 → 40.02 ms |
| Charged boundary | 27.04 → 26.90 ms | 26.22 → 26.50 ms |
| Wall-slice continuation | 10.61 → 10.37 s | 7.46 → 7.31 s |

These medians use one warmup and three timed calls per case, as above.
The sub-millisecond changes in boundary transport are small enough that
the timing alone gives little evidence for a change in performance.

## Reproduction

We used macOS 27.2.1 on arm64, Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1
and Numba 0.68.1, with one BLAS thread and one or four Numba workers.
The first twelve one-worker release cases used the original fixed-thread
driver, so their JSON omits the thread field. Each JSON file records the package
source digest. The original comparison used `62fa640` and `98d4226`, while the
final transport comparison used `37dd223` and `f16576e`. To compare the
original release baseline with the current checkout, run the following
from the repository root with the project environment active.

```sh
mkdir -p build/release
git archive 62fa640 src | tar -x -C build/release
for version in release refactor
do
    tree="$PWD/src"
    if [ "$version" = release ]; then tree="$PWD/build/release/src"; fi
    export PYTHONPATH="$tree"
    for trial in 1 2 3
    do
        python benchmarks/run.py "build/$version-cold-$trial" --cold
    done
    for n in 1 4
    do
        out="build/$version-$n"
        python benchmarks/run.py "$out" --threads "$n"
        python benchmarks/run.py "$out" --threads "$n" --case continuation
        python benchmarks/kernels.py "$out" --threads "$n"
        python benchmarks/kernels.py "$out" --threads "$n" --contractions
    done
done
unset PYTHONPATH
for n in 1 4
do
    python benchmarks/compare.py "build/release-$n" "build/refactor-$n"
done
```
