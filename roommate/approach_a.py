"""Approach A (baseline): score every pair with c_ij, then pair greedily from the top."""

from . import progress
from .load import feature_matrix
from .matching import by_gender, greedy_pairs, n_pairs_for
from .scoring import pair_scores


def match_a(cohort, weights=None, single_rooms=None):
    C = pair_scores(feature_matrix(cohort), weights=weights)

    def per_pool(members, n_single):
        return greedy_pairs(members, C, n_pairs_for(len(members), n_single))

    result = by_gender(cohort, per_pool, single_rooms)
    progress.record("match A", pairs=len(result.pairs), singles=len(result.singles))
    return result
