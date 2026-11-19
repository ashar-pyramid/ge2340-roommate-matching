"""Learn the pair-score weights from students' own profile ratings (supervised learning).

Each respondent rated 5 made-up profiles from 1 to 5. For every (respondent, profile)
rating we know the 9 per-question similarities, so we fit

    rating ~ a + sum_k b_k * sim_k(respondent, profile),   b_k >= 0

with non-negative least squares. The learned weights are w_k = b_k / sum(b_k), so they
plug straight into the pair score c_ij and can be read as "how much each habit matters".

Honesty rules:
- Weights are judged only on respondents the model did NOT see (grouped cross-validation),
  compared with the fixed equal weights on exactly the same held-out people.
- Bootstrap over respondents shows how stable each weight is.
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

from . import schema as S
from .load import feature_matrix, profile_matrix
from .scoring import DEFAULT_WEIGHTS, feature_similarities, weight_vector


def rating_examples(cohort):
    """Build one row per rating: (respondent position, 9 similarities, rating)."""
    X = feature_matrix(cohort)
    sims = feature_similarities(X, profile_matrix())  # (students, 5, 9)
    groups, feats, y = [], [], []
    for r in range(len(cohort)):
        for k, letter in enumerate("ABCDE"):
            rating = cohort[f"rating_{letter}"].iloc[r]
            if pd.notna(rating):
                groups.append(r)
                feats.append(sims[r, k])
                y.append(float(rating))
    return np.array(groups), np.array(feats), np.array(y)


def fit_weights(F, y):
    """Non-negative least squares with a free intercept. Returns weights summing to 1."""
    A = np.column_stack([F, np.ones(len(F)), -np.ones(len(F))])  # intercept = a+ - a-
    coef, _ = nnls(A, y)
    b = coef[: F.shape[1]]
    if b.sum() <= 0:  # nothing predictive: fall back to equal weights
        return np.full(F.shape[1], 1 / F.shape[1])
    return b / b.sum()


def as_dict(w):
    return {name: float(v) for name, v in zip(S.FEATURE_NAMES, w)}


def _spearman(F, y, w):
    return spearmanr(F @ w, y)[0]


def cross_validate(cohort, folds=5, repeats=5, seed=0):
    """Held-out agreement (Spearman) of learned vs equal weights, split by respondent."""
    groups, F, y = rating_examples(cohort)
    people = np.unique(groups)
    rng = np.random.default_rng(seed)
    equal = weight_vector(DEFAULT_WEIGHTS)
    rows = []
    for rep in range(repeats):
        order = rng.permutation(people)
        for f, test_people in enumerate(np.array_split(order, folds)):
            test = np.isin(groups, test_people)
            w = fit_weights(F[~test], y[~test])
            rows.append({"repeat": rep, "fold": f, "test_people": len(test_people),
                         "spearman_learned": _spearman(F[test], y[test], w),
                         "spearman_equal": _spearman(F[test], y[test], equal)})
    return pd.DataFrame(rows)


def bootstrap_weights(cohort, n_boot=300, seed=0):
    """Refit on respondents resampled with replacement; returns one row per refit."""
    groups, F, y = rating_examples(cohort)
    people = np.unique(groups)
    by_person = {p: np.flatnonzero(groups == p) for p in people}
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        pick = rng.choice(people, size=len(people), replace=True)
        idx = np.concatenate([by_person[p] for p in pick])
        rows.append(fit_weights(F[idx], y[idx]))
    return pd.DataFrame(rows, columns=S.FEATURE_NAMES)


def learn(cohort, n_boot=300, seed=0):
    """Fit on everyone, plus cross-validation and bootstrap. Returns a results dict."""
    groups, F, y = rating_examples(cohort)
    w = fit_weights(F, y)
    cv = cross_validate(cohort, seed=seed)
    boot = bootstrap_weights(cohort, n_boot=n_boot, seed=seed)
    table = pd.DataFrame({
        "question": [S.FEATURE_LABELS[n] for n in S.FEATURE_NAMES],
        "learned_weight": w,
        "low_90": boot.quantile(0.05).to_numpy(),
        "high_90": boot.quantile(0.95).to_numpy(),
        "equal_weight": weight_vector(DEFAULT_WEIGHTS),
    }).sort_values("learned_weight", ascending=False)
    return {
        "weights": as_dict(w),
        "table": table,
        "cv": cv,
        "cv_summary": {
            "spearman_learned_mean": float(cv["spearman_learned"].mean()),
            "spearman_equal_mean": float(cv["spearman_equal"].mean()),
            "learned_better_share": float((cv["spearman_learned"] > cv["spearman_equal"]).mean()),
            "folds": int(len(cv)),
        },
    }
