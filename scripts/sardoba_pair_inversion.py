"""Common-weight inversion of connected LOS pair networks."""

import numpy as np


def solve_network(edges, values, n, weight):
    """All columns share the same complete sample and edge weights. Anchor the first date."""
    if np.any(weight < 0) or not np.all(np.isfinite(weight)):
        raise ValueError("Expected nonnegative finite weights")
    design = np.eye(n)[edges[:, 1], 1:] - np.eye(n)[edges[:, 0], 1:]
    root = np.sqrt(weight)[:, None]
    fit, _, rank, _ = np.linalg.lstsq(root * design, root * values, rcond=None)
    if rank != n - 1:
        raise ValueError("Disconnected pair network")
    return np.vstack([np.zeros(values.shape[1]), fit])
