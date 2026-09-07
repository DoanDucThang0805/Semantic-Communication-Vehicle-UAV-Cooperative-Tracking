from __future__ import annotations

import numpy as np


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired bootstrap of mean(a-b); caller supplies one value per sequence."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("Paired arrays must be non-empty, one-dimensional, and equal.")
    rng = np.random.default_rng(seed)
    delta = a - b
    draws = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        draws[i] = delta[rng.integers(0, len(delta), len(delta))].mean()
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean_difference": float(delta.mean()),
        "ci_low": float(np.quantile(draws, alpha)),
        "ci_high": float(np.quantile(draws, 1.0 - alpha)),
        "n_sequences": int(len(delta)),
        "bootstrap_samples": int(n_samples),
        "confidence": float(confidence),
    }
