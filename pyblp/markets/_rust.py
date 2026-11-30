"""Optional native kernels for first-choice micro moments."""

import ctypes
import os
from typing import Optional, Tuple

import numpy as np

from ..utilities.basics import Array


_library_path = os.environ.get('PYBLP_RUST_LIBRARY')
# Keep the GIL while Rust borrows the callback's NumPy buffer.
_library = ctypes.PyDLL(_library_path) if _library_path else None
if _library is not None:
    _library.first_choice_category.argtypes = (
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
    )
    _library.first_choice_category.restype = ctypes.c_size_t
    _library.classify_agent_weights.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
    _library.classify_agent_weights.restype = ctypes.c_uint8


def supports(array: Array) -> bool:
    """The native kernels read a nonempty, aligned, row-major matrix of native doubles."""
    return (
        _library is not None and array.ndim == 2 and array.size > 0 and array.dtype == np.float64 and
        array.flags.c_contiguous and array.flags.aligned
    )


def find_first_choice_category(values: Array) -> Optional[Tuple[Array, Array]]:
    """Return the product mask and demographic column when every value matches the factored form."""
    assert _library is not None and supports(values)
    rows, columns = values.shape
    choices = np.empty(columns, np.bool_)
    column = _library.first_choice_category(values.ctypes.data, rows, columns, choices.ctypes.data)
    return (choices, values[:, column]) if column < columns else None


def classify_agent_weights(weights: Array) -> Optional[bool]:
    """Report whether finite agent-only weights are constant across agents."""
    assert _library is not None and supports(weights)
    kind = _library.classify_agent_weights(weights.ctypes.data, *weights.shape)
    return kind == 2 if kind else None
