"""Summarize Monte Carlo dropout passes with NumPy.

The server (PyTorch) and the in-browser engine (ONNX Runtime) both produce a stack
of sigmoid probability maps from repeated stochastic passes; this turns that stack
into the mean vessel probability and the per-pixel variance used as uncertainty.
"""

from __future__ import annotations

import numpy as np


def summarize_passes(passes) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, variance) maps from an (n, H, W) stack of probabilities.

    Variance uses the n - 1 denominator, matching ``torch.var``'s default, so both
    engines report the same uncertainty.
    """
    stack = np.asarray(passes, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError("At least two stochastic passes of shape (H, W) are required.")
    mean = stack.mean(axis=0, dtype=np.float32)
    variance = stack.var(axis=0, ddof=1, dtype=np.float32)
    return mean, variance
