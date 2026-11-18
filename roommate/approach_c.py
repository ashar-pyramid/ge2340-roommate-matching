"""Approach C (main): maximum-weight matching with Edmonds' blossom algorithm.

Edge weight:  w_ij = (c_ij + t_ij) * (s_i + s_j) / 2
  c_ij: questionnaire pair score; t_ij: text score (t_ij = c_ij when text is missing);
  s_i:  intended length of stay (1/3, 2/3 or 1).
Run separately per gender. Single rooms are zero-weight dummy nodes: a student
matched to a dummy gets a single room.
"""

import networkx as nx
import numpy as np

from . import progress
from .load import feature_matrix
from .matching import Matching, by_gender, n_pairs_for
from .scoring import pair_scores
from .text import text_scores


def edge_weights(cohort, weights=None, use_text=True, use_stay=True):
    """Return (W, C, text_method). W is the matrix C actually maximises."""
    C = pair_scores(feature_matrix(cohort), weights=weights)
    if use_text:
        T, method = text_scores(cohort["text"].tolist(), C)
    else:
        T, method = C, "off"
    s = cohort["s"].to_numpy(dtype=float) if use_stay else np.ones(len(cohort))
    W = (C + T) * (s[:, None] + s[None, :]) / 2
    return W, C, method


def max_weight_pairs(members, W, n_single):
    """Best set of pairs for one pool, with n_single students going to single rooms."""
    n_pairs = n_pairs_for(len(members), n_single)
    n_dummies = len(members) - 2 * n_pairs
    G = nx.Graph()
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            i, j = members[a], members[b]
            G.add_edge(i, j, weight=float(W[i, j]))
    dummies = [("single", d) for d in range(n_dummies)]
    for d in dummies:
        for i in members:
            G.add_edge(d, i, weight=0.0)
    G.add_nodes_from(members)
    mate = nx.max_weight_matching(G, maxcardinality=True)
    pairs, singles = [], []
    for u, v in mate:
        if isinstance(u, tuple) or isinstance(v, tuple):
            singles.append(v if isinstance(u, tuple) else u)
        else:
            pairs.append((min(u, v), max(u, v)))
    placed = {i for p in pairs for i in p} | set(singles)
    singles += [i for i in members if i not in placed]  # pool of one student
    return Matching(sorted(pairs), sorted(singles))


def match_c(cohort, weights=None, single_rooms=None, use_text=True, use_stay=True):
    W, _, method = edge_weights(cohort, weights, use_text, use_stay)
    result = by_gender(cohort, lambda members, n: max_weight_pairs(members, W, n), single_rooms)
    result.info["text_method"] = method
    progress.record("match C", pairs=len(result.pairs), singles=len(result.singles),
                    text_method=method)
    return result
