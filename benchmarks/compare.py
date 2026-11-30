"""Compare estimates saved by petrin.py: python compare.py reference.npz other.npz [...]."""
import sys

import numpy as np

reference = np.load(sys.argv[1])
theta0 = reference['theta'].ravel()
se0 = np.sqrt(np.diag(reference['covariances']))
print(f"{sys.argv[1]}: {float(reference['elapsed']):.1f}s, objective {float(reference['objective']):.10f}")
for path in sys.argv[2:]:
    other = np.load(path)
    theta = other['theta'].ravel()
    se = np.sqrt(np.diag(other['covariances']))
    print(
        f"{path}: {float(other['elapsed']):.1f}s ({float(reference['elapsed']) / float(other['elapsed']):.1f}x), "
        f"objective {float(other['objective']):.10f}, "
        f"max relative difference in theta {np.max(np.abs(theta - theta0) / np.abs(theta0)):.2e}, "
        f"in standard errors {np.max(np.abs(se - se0) / se0):.2e}"
    )
