"""Approach B: K-Means on standardised lifestyle answers, then greedy pairing inside each cluster.

Known weakness (stated in Phase 1): odd-sized clusters leave students over. Leftovers
are paired greedily across clusters, and their number is recorded in info["leftovers"].
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import progress
from .load import feature_matrix
from .matching import Matching, by_gender, drop_worst_pairs, greedy_pairs, n_pairs_for
from .scoring import pair_scores

K_RANGE = range(2, 7)


def choose_k(Z, seed=0):
    """Pick the number of clusters (2-6) with the best silhouette score."""
    best_k, best_s = 1, -1.0
    for k in K_RANGE:
        if k >= len(Z):
            break
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(Z, labels)
        if s > best_s:
            best_k, best_s = k, s
    return best_k


def cluster(X, seed=0):
    """Standardise features and cluster; returns a label per row."""
    if len(X) < 3:
        return np.zeros(len(X), dtype=int)
    Z = StandardScaler().fit_transform(X)
    Z = np.nan_to_num(Z)  # a feature everyone answered the same way has zero spread
    k = choose_k(Z, seed)
    if k == 1:
        return np.zeros(len(X), dtype=int)
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)


def match_b(cohort, weights=None, single_rooms=None, seed=0):
    X = feature_matrix(cohort)
    C = pair_scores(X, weights=weights)

    def per_pool(members, n_single):
        labels = cluster(X[members], seed)
        result = Matching(info={"clusters": {}, "leftovers": 0})
        leftovers = []
        for lab in sorted(set(labels)):
            group = [m for m, l in zip(members, labels) if l == lab]
            m = greedy_pairs(group, C, len(group) // 2)
            result.pairs += m.pairs
            leftovers += m.singles
        result.info["leftovers"] = len(leftovers)
        result.info["clusters"] = int(len(set(labels)))
        rest = greedy_pairs(leftovers, C, len(leftovers) // 2)
        result.pairs += rest.pairs
        result.singles += rest.singles
        return drop_worst_pairs(result, C, n_pairs_for(len(members), n_single))

    out = by_gender(cohort, per_pool, single_rooms)
    progress.record("match B", pairs=len(out.pairs), singles=len(out.singles),
                    clusters=out.info.get("clusters"), leftovers=out.info.get("leftovers"))
    return out
