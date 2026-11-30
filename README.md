# PyBLP Fast

**A performance-focused PyBLP fork for structural demand and supply estimation.**

`pyblp_fast` accelerates selected non-nested random-coefficients logit calculations, including analytical derivatives, micro moments, and supply Jacobians. It retains general code paths for unsupported layouts and is checked against the bundled stock PyBLP 1.3.0 implementation.

Maintained by **Mirlind Mustafa**, based on original **PyBLP by Jeff Gortmaker and Christopher Conlon**. This is an independent research fork, not an official PyBLP release.

## What changes

- Factored probability derivatives and matrix contractions reduce large temporary product-by-agent-by-parameter arrays.
- Supported delta contractions cache exponentiated heterogeneous utilities.
- Micro-moment and supply Jacobians reuse contractions, product categories, and firm sums.
- GMM moment Jacobians use direct cross-products.
- Well-conditioned square systems can use LU-based inversion, with an SVD fallback for unsuitable matrices.
- Parallel workers can limit BLAS threads; record arrays are serialized by field and market utilities are computed lazily.

The main acceleration is for non-nested demand with ordinary, product-independent demographics. The delta fast path has additional requirements on fixed-point settings, epsilon scaling, and agent availability. Nested demand and unsupported layouts retain general computations. Read [development notes](docs/development-notes.md) for implementation details.

## Install

Use a dedicated environment: official PyBLP and these independent forks all import as `pyblp` and should not be installed together.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "pyblp-fast[examples] @ git+https://github.com/mmecon/pyblp_fast.git"
```

From a checkout, use `python -m pip install '.[examples]'`. The distribution name is `pyblp-fast`; normal scripts continue to use:

```python
import pyblp
pyblp.options.digits = 3

# Use the familiar Problem, Formulation, Integration, and results APIs.
```

Start with the [upstream examples and model documentation](https://pyblp.readthedocs.io/en/stable/), then check numerical results for your specification. This fork does not add the separate national-pricing or dynamic-demand extensions.

## Verify and benchmark

From an installed checkout:

```sh
python tests/release_smoke.py
python benchmarks/equivalence.py /tmp/fast-equivalence.npz
PYBLP_PATH=stock python benchmarks/equivalence.py /tmp/stock-equivalence.npz
python benchmarks/equivalence.py --compare /tmp/stock-equivalence.npz /tmp/fast-equivalence.npz
```

The smoke test is assertion based and requires no pytest. The supplied derivative tests can also be run with `python -m pip install '.[test]'` followed by `pytest tests/test_tangents.py`.

For the Petrin micro-moments objective and gradient workload:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmarks/petrin.py grad 1 /tmp/fast-gradient.npz
PYBLP_PATH=stock OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmarks/petrin.py grad 1 /tmp/stock-gradient.npz
python benchmarks/compare.py /tmp/stock-gradient.npz /tmp/fast-gradient.npz
```

`stock/` is an unchanged comparison implementation, excluded from installed package discovery. The bundled upstream example CSVs are included in the installed package; unrelated MATLAB research materials and local notebooks are not distributed.

## Current validation evidence

Fresh checks on 29 November 2026 compared **324 arrays** across nine simulated cases, two parameter vectors, and two inverse settings. Cases included supply, product/agent micro moments, second choices, partial ownership, chunking, nested fallback, and multiprocessing. NaN patterns matched. The largest stock-scaled differences were approximately `8.3e-15` for the objective, `4.6e-11` for the gradient, and `5.0e-9` for parameter covariances.

A fixed-parameter Petrin objective-and-gradient spot check took **15.03 seconds with stock PyBLP and 1.10 seconds with this fork**, using one process and one OpenBLAS thread, Python 3.12.13, NumPy 2.5.0, and SciPy 1.18.0. These were **single runs**, without Rust. This is not a full-estimation time or a universal speedup. Rounding-sensitive Hessians and ill-conditioned specifications need their own checks.

The machine-readable evidence and scope are in [validation/audit-2026-11-29.json](validation/audit-2026-11-29.json). Historical development timings are not a guarantee or a substitute for reproducing your own workload.

## Optional Rust checks

The NumPy backend works without a Rust compiler. Optional kernels check selected first-choice micro-moment factorization and agent-only weights; NumPy still performs the contractions. Build the library manually if you want to investigate that path:

```sh
mkdir -p build
rustc --edition 2021 --crate-type cdylib -O rust/kernels.rs -o build/libpyblp_kernels.dylib
```

On Linux use the `.so` suffix. Set `PYBLP_RUST_LIBRARY` to the library's absolute path **before importing** `pyblp`. Leave it unset for the NumPy path. An explicitly invalid library path raises a loading error; unset the variable to return to NumPy. The optional native path was not rebuilt or rerun in the current release audit.

## License and citation

MIT, retaining the original PyBLP notice and adding attribution for Mirlind Mustafa's modifications. See [LICENSE.txt](LICENSE.txt), [NOTICE](NOTICE), and [CITATION.cff](CITATION.cff). Cite the fork and the original PyBLP methods relevant to your work.
