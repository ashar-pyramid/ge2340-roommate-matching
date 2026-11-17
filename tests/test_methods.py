import itertools

import numpy as np
import pytest

from roommate import schema as S
from roommate.approach_a import match_a
from roommate.approach_b import match_b
from roommate.approach_c import match_c, max_weight_pairs
from roommate.clean import clean
from roommate.evaluate import ratings_check, simulate, summarise
from roommate.fake import make_fake
from roommate.load import encode, feature_matrix, load_responses
from roommate.matching import check_valid, greedy_pairs
from roommate.scoring import pair_scores
from roommate.text import text_scores


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "fake.csv"
    make_fake(60, seed=2).to_csv(path, index=False)
    c, _ = clean(encode(load_responses(path)))
    return c


def test_c_beats_the_greedy_trap():
    # Greedy grabs 0-1 (0.9) and is then forced into 2-3 (0.0): total 0.9.
    # The best total is 0-2 + 1-3 = 0.8 + 0.8 = 1.6.
    W = np.array([[0, .9, .8, 0],
                  [.9, 0, 0, .8],
                  [.8, 0, 0, 0],
                  [0, .8, 0, 0]])
    greedy = greedy_pairs([0, 1, 2, 3], W, 2)
    best = max_weight_pairs([0, 1, 2, 3], W, 0)
    assert sum(W[p] for p in greedy.pairs) == pytest.approx(0.9)
    assert sum(W[p] for p in best.pairs) == pytest.approx(1.6)


def test_c_matches_brute_force_on_small_pools():
    rng = np.random.default_rng(0)
    for n in (4, 5, 6, 7):
        W = rng.random((n, n)); W = (W + W.T) / 2
        best = max_weight_pairs(list(range(n)), W, 0)
        brute = 0.0
        for perm in itertools.permutations(range(n)):
            pairs = [tuple(sorted(perm[k:k + 2])) for k in range(0, n - 1, 2)]
            brute = max(brute, sum(W[p] for p in pairs))
        assert sum(W[p] for p in best.pairs) == pytest.approx(brute)


@pytest.mark.parametrize("fn", [match_a, match_b, match_c])
def test_every_method_is_valid(cohort, fn):
    check_valid(fn(cohort), cohort)


@pytest.mark.parametrize("fn", [match_a, match_b, match_c])
def test_every_method_respects_single_rooms(cohort, fn):
    m = fn(cohort, single_rooms={"Male": 4, "Female": 3})
    check_valid(m, cohort)
    for g, s in (("Male", 4), ("Female", 3)):
        n = int((cohort["gender"] == g).sum())
        singles = sum(cohort["gender"].iloc[i] == g for i in m.singles)
        assert singles == s + (n - s) % 2


def test_c_without_extras_never_has_lower_total_score_than_a(cohort):
    a = summarise(match_a(cohort), cohort)
    c = summarise(match_c(cohort, use_text=False, use_stay=False), cohort)
    assert c["pairs"] == a["pairs"]
    assert c["mean_score"] >= a["mean_score"] - 1e-9


def test_b_records_leftovers(cohort):
    m = match_b(cohort)
    assert "leftovers" in m.info and m.info["leftovers"] >= 0


def test_text_score_stays_in_range_and_falls_back_to_c(cohort):
    C = pair_scores(feature_matrix(cohort))
    T, _ = text_scores(cohort["text"].tolist(), C)
    no_text = ~cohort["has_text"].to_numpy()
    assert np.allclose(T[no_text], C[no_text])
    assert T.min() >= C.min() - 1e-9 and T.max() <= C.max() + 1e-9


def test_ratings_check_runs(cohort):
    summary, long = ratings_check(cohort)
    assert summary["ratings"] == len(long) == 5 * len(cohort)
    assert -1 <= summary["spearman_pooled"] <= 1


def test_simulated_cohort_has_requested_size_and_valid_answers(cohort):
    sim = simulate(cohort, 300)
    assert abs(len(sim) - 300) <= 1
    for name in S.FEATURE_NAMES:
        lo, hi = S.FEATURES[name][2], S.FEATURES[name][3]
        assert sim[name].between(lo, hi).all()
    check_valid(match_c(sim), sim)
