# Historical development notes

The following notes were supplied with the development copy. They describe
experiments from different development sessions, including older implementations.
They are retained as context, not as a general speed guarantee. Not every timing
cell has a matching saved artifact in this release. The fresh release audit is
`validation/audit-2026-11-29.json`; the user-facing README distinguishes the fixed-
parameter spot check from full estimation. Local filesystem paths have been
replaced with portable repository paths.

# pyblp_fast: a faster copy of pyBLP 1.3.0

This folder holds a copy of stock pyBLP 1.3.0 (`pyblp/`) with speed-ups for models without nesting. It is checked
against the unmodified package (`stock/pyblp/`) on Petrin (2002), the micro moments tutorial (with a supply side),
using a separate development notebook that is not included in this release.

Usage: put this folder first on the path, then `import pyblp` as usual:

```python
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))  # repository root; prefer isolated installation
import pyblp
pyblp.options.digits = 3
```

Benchmarks are in `benchmarks/petrin.py` (`python petrin.py eval|grad|estimate|profile [processes] [output.npz]`;
`PYBLP_PATH=./stock` runs stock pyBLP instead).

## Optional Rust kernels

Rust can check whether first-choice micro part values factor into an agent demographic and a product category.
It can also identify finite, agent-only survey weights and tell whether they are constant across agents in the
same pass. Both kernels work on aligned, C-contiguous `float64` arrays. Other layouts and data types use the
NumPy checks. NumPy still performs the moment and Jacobian contractions.

For the full two-step Petrin estimate with Apple Accelerate, Python 3.12.13, NumPy 2.5.0, SciPy 1.18.0, and one
BLAS thread per process, the optional kernels reduced serial runtime by 25%. The six-process comparison was
repeated in reverse order and had more variable timings.

| Processes | NumPy checks | Rust checks |
| --- | ---: | ---: |
| 1 (one run per path) | 56.6 s | 42.5 s |
| 6 (two runs per path) | 21.3–25.1 s | 20.0–21.0 s |

All saved model outputs, including the gradient, Hessian, and parameter covariances, matched bit for bit
within each pair. All nine simulated equivalence cases also matched bit for bit with both inverse settings.

Build the shared library with `rustc` and set `PYBLP_RUST_LIBRARY` to its absolute path before importing `pyblp`.
With the variable unset, `pyblp` uses the NumPy path. The build command below uses the macOS library suffix.
Use `.so` on Linux. The Rust source uses the standard library only.

```sh
build_dir=$(mktemp -d)
rustc --edition 2021 --crate-type cdylib -O rust/kernels.rs -o "$build_dir/libpyblp_kernels.dylib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYBLP_RUST_LIBRARY= python benchmarks/petrin.py estimate 1 "$build_dir/numpy.npz"
PYBLP_RUST_LIBRARY="$build_dir/libpyblp_kernels.dylib" python benchmarks/petrin.py estimate 1 "$build_dir/rust.npz"
```

Replace `1` with `6` in both runs to compare with six processes.

## Development Petrin performance (historical)

The full two-step estimate uses the same BFGS and SQUAREM tolerances, both finite-difference Hessians, 1,000 agents
per market, and clustered standard errors. The comparison below was run on the M1 Pro with Python 3.12.13,
NumPy 2.5.0 and SciPy 1.18.0, with one BLAS thread per process. The first two columns use the same conda OpenBLAS installation. Each six-process
OpenBLAS timing was repeated with a fresh worker pool. The other cells are single runs.

| Processes | Previous fast copy, OpenBLAS | Current copy, OpenBLAS | Current copy, Apple Accelerate |
| --- | ---: | ---: | ---: |
| 1 | 131.7 s | 66.4 s | 54.7 s |
| 6 | 68.1–72.2 s | 44.2–44.8 s | 42.8 s |

The earlier six-process result of 34.5 s was recorded in a different timing session. On the same OpenBLAS setup,
the previous and current copies converged to objectives of 182.7195263107 and 182.7195263143. The largest relative
change was 3.3e-6 in a nonlinear parameter and 6.3e-7 in a clustered standard error.

The Accelerate measurements used macOS wheels of the same NumPy and SciPy versions in a temporary directory.
Four Accelerate workers took 44.8 s. The final Hessian's smallest eigenvalue was sensitive to rounding at the
default finite-difference step of 1.49e-8. It was +0.367 on OpenBLAS and −0.796 on Accelerate at their respective
estimates. In a separate check at identical estimates and GMM weights, a step of 1e-5 gave +0.3941 and +0.3937.
All timings above include the Hessians at the default step.

At Petrin's published parameters, the current OpenBLAS objective differed from stock pyBLP by 4.9e-10 and the
largest absolute gradient difference was 1.1e-6. Across nine simulated models at two parameter vectors with both
inverse settings, the largest gradient and covariance differences, scaled by the largest absolute stock entry,
were 5.0e-11 and 5.0e-9. The focused pytest run passed 159 cases and skipped 48, including passing
finite-difference gradient checks with a supply side, micro moments, and product-specific demographics.

Run from this directory to reproduce the workload, using the Python environment you want to measure.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmarks/petrin.py estimate 6 /tmp/petrin-six.npz
```

The implementation uses NumPy and SciPy. With non-nested demand and ordinary demographics, each direct utility
derivative factors into a product characteristic and an agent characteristic. The solver differentiates market
shares for all parameters together. Micro moments can then sum derivatives over a vehicle category, and markups
can sum them over a firm, without building a product-by-agent array for every parameter. For a typical Petrin
market, a single stack of those arrays occupied about 18 MiB. Micro part callbacks still accept arbitrary values.
The category optimization verifies every value before sharing a sum between parts. The GMM gradient also uses
instrument–Jacobian matrix products directly, avoiding an observations-by-instruments-by-parameters array.

## Original optimizations

The logit formulas below apply to models without nesting. Nested models retain the general probability formulas.

1. **Delta contraction** (`Market.compute_delta`). Exponentiated utilities factor as exp(delta_j) * exp(mu_ji), so mu
   is exponentiated once per solve. Each iteration then takes two matrix-vector products instead of exponentiating a
   J x I matrix. Scaling by the largest delta and each agent's largest mu keeps every factor at most one. When delta
   varies by more than 300 across products, an iteration falls back to the stock computation. Applies to the default
   `fp_type='safe_linear'` without agent-specific availability.
2. **Probability tangents with respect to xi** (`update_probabilities_by_parameter_tangent_mapping`). The product of
   the J x J x I tensor dP/dxi with xi's Jacobian has the closed form P_ji (v_j - sum_k P_ki v_k), so the tensor is never
   formed. This was the slowest step of micro moment Jacobians.
3. **Supply-side (markup) Jacobian** (`compute_eta_by_theta_jacobian`). Each parameter's capital-delta tangent is
   multiplied by eta without forming it. One product over products is left per parameter (ownership times probability
   tangents). With the usual 0/1 firm ownership matrix, that product is a sum within firms (`np.add.reduceat`).
   Utility-derivative tangents, which vary across products only through a column of X1/X2 derivatives, are never formed
   (`contract_utility_derivatives_by_parameter_tangent`).
4. **Micro moment Jacobians** (`compute_micro_dataset_contributions`, `compute_micro_contributions`). Weights tangents
   are views of one stacked array, so each micro part's Jacobian is one matrix-vector product for all parameters,
   instead of a Python loop over parameters.
5. **Pseudo-inverses** (`utilities/algebra.py: pseudo_invert`). With `options.pseudo_inverses=True` (the default),
   stock pyBLP inverts with `scipy.linalg.pinv`, an SVD. For a well-conditioned square matrix, the pseudo-inverse equals
   the inverse up to rounding, so the inverse comes from an LU factorization when LAPACK's reciprocal condition estimate
   exceeds 1e6 * N * eps. Otherwise `pinv` is used as before.
6. **Parallel workers** (`utilities/basics.py: parallel`). Stock `pyblp.parallel` lets every worker start a full set of
   BLAS threads, so 6 workers fight over 8 cores and run no faster than one process. Workers now get one BLAS thread
   each (`threads_per_process=1`; pass `None` for the old behavior).

7. **Agent weights** (`Market.agent_weights`). Agent data are numpy record arrays, so `agents.weights` is a strided
   view, and products with it don't use BLAS: a weighted sum over agents was about 7 times slower than with a
   contiguous copy. Each market keeps one.
8. **Sending markets to workers** (`primitives.py: Container.__getstate__`, `Market.mu`). Records with object fields
   (the IDs) are pickled record by record, which took 22 ms per Petrin market. They are now pickled field by field
   (1.5 ms). Mu is computed when first needed, which with `pyblp.parallel` happens in the worker instead of serially
   in the main process, and keeps mu out of what is sent.

## Earlier benchmark results (historical)

Petrin (2002) as in the notebook (13 markets, about 185 products and 1,000 agents each, 13 nonlinear parameters, 10
micro moments, supply side). Timed on this M1 Pro (6 performance + 2 efficiency cores, OpenBLAS), with nothing else
heavy running.

| Petrin run | Stock 1.3.0 | Fast, 1 process | Fast, 6 processes |
| --- | --- | --- | --- |
| Full two-step estimation (`estimate`) | 811.9 s (13.5 min) | 99.9 s (8.1x) | **34.5 s (23.5x)** |
| Objective and gradient at the starting values (`grad`) | 13.1 s | 2.3–2.6 s | 2.3 s (incl. pool startup) |
| Same plus the default finite-difference Hessian (`eval`) | 218.6 s | 21.0 s | 8.8 s (incl. pool startup) |

The notebook took 14.5 min. Stock pyBLP is no faster with 6 processes (13.3 s vs 13.4 s for `grad`), because each
worker starts a full set of BLAS threads.

All three estimations converge to the same GMM objective, 182.71952 (stock 182.7195262100, fast 182.7195263835 and
182.7195264528). Relative to stock, theta differs by at most 2.9e-6 (serial) and 6.9e-6 (parallel), and standard
errors by at most 5.8e-7. These are differences in where BFGS stops (gtol 1e-4), from rounding.

At fixed parameters with classic inverses (`PSEUDO_INVERSES=0`), the Petrin objective matches stock to 1.5e-12,
delta to 7.5e-16, and parameter covariances to 3.4e-10. The gradient matches to 1.3e-7. That is rounding noise:
Petrin's gradient is that sensitive, and stock's own gradient moves by 3.9e-7 between `pinv` and `inv`.

`benchmarks/equivalence.py` evaluates nine small simulated problems at true and perturbed parameters with stock and
fast pyBLP. All have a supply side with excluded instruments and micro moments. The cases are:
- second-choice micro data (3-D weights);
- micro computation chunks;
- single-product firms (dense ownership path);
- partial ownership (dense path);
- a log random coefficient;
- `epsilon_scale=0.7`;
- nesting (stock code paths);
- 2 processes.

Over all cases, with either kind of inverse, the largest relative differences were:

| Output | Largest relative difference |
| --- | --- |
| Objective | 8e-15 |
| Delta | 5e-16 |
| Micro moments | 2e-15 |
| Gradient | 5e-11 |
| Covariances | 4e-9 |
| Elasticities, diversion ratios, consumer surpluses, equilibrium prices | 6e-15 |

## Using it in the notebook

1. Put this folder first on the path (above). These are historical development measurements; see the release README for fresh validation.
2. For processes: worker processes can't receive lambdas, or anything defined in the notebook itself. Move the
   micro-moment functions into a `.py` file as small classes and import them; `benchmarks/petrin.py` has `Weights`,
   `Values`, `Ratio`, and `RatioGradient` for Petrin. Then wrap the solve in `with pyblp.parallel(6):`.

## Caveats

- The factored derivatives require non-nested demand and product-independent demographics.
  The delta contraction's fast path also needs the default `fp_type='safe_linear'`, no
  agent-specific availability, and `epsilon_scale=1`; otherwise the stock code runs.
- Product-specific demographics (3-D) use the general supply Jacobian. The large BLP objective-gradient test
  exercises this branch.
- `benchmarks/equivalence.py` compares model outputs directly with stock. `tests/test_tangents.py` checks the grouped
  derivatives against an explicit probability Jacobian, including agent chunks and mixed survey weights.
