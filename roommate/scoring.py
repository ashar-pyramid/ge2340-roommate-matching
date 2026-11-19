"""Questionnaire pair score c_ij and the features behind it.

For each feature k:  sim_k(i, j) = 1 - |x_ik - x_jk| / (max_k - min_k)   (0..1)
Pair score:          c_ij = sum_k w_k * sim_k(i, j), with weights summing to 1.
"""

import numpy as np

from . import progress, schema as S

# Default: all nine features count equally. Pass weights=... to use other weights.
DEFAULT_WEIGHTS = {name: 1.0 for name in S.FEATURE_NAMES}


def weight_vector(weights=None):
    weights = DEFAULT_WEIGHTS if weights is None else weights
    w = np.array([float(weights[name]) for name in S.FEATURE_NAMES])
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be non-negative and not all zero.")
    return w / w.sum()


def _ranges():
    return np.array([S.FEATURES[n][3] - S.FEATURES[n][2] for n in S.FEATURE_NAMES], dtype=float)


def feature_similarities(X, Y=None):
    """Per-feature similarity for every pair: array of shape (len(X), len(Y), 9)."""
    Y = X if Y is None else Y
    diff = np.abs(X[:, None, :] - Y[None, :, :])
    return 1.0 - diff / _ranges()


def pair_scores(X, Y=None, weights=None):
    """Matrix of pair scores c. With one argument, c[i, j] compares students i and j."""
    # clip only removes floating-point rounding such as 1.0000000000000002
    if Y is None:
        progress.record("pair scores", students=len(X), pairs=len(X) * (len(X) - 1) // 2)
    return np.clip(feature_similarities(X, Y) @ weight_vector(weights), 0.0, 1.0)


def explain_pair(x_i, x_j, weights=None, top=2):
    """Which features make this pair fit well or badly.

    Returns (best, worst): lists of (feature label, contribution) sorted by contribution,
    where contribution = w_k * sim_k.
    """
    sims = 1.0 - np.abs(np.asarray(x_i, float) - np.asarray(x_j, float)) / _ranges()
    contrib = weight_vector(weights) * sims
    order = np.argsort(contrib)
    labels = [S.FEATURE_LABELS[S.FEATURE_NAMES[k]] for k in range(len(contrib))]
    best = [(labels[k], float(contrib[k])) for k in order[::-1][:top]]
    worst = [(labels[k], float(contrib[k])) for k in order[:top]]
    return best, worst
