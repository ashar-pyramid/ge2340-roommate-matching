import numpy as np
import pandas as pd
import pytest

from roommate import schema as S
from roommate.approach_a import match_a
from roommate.clean import clean
from roommate.fake import make_fake
from roommate.load import encode, feature_matrix, load_responses, profile_matrix
from roommate.matching import check_valid, greedy_pairs
from roommate.scoring import explain_pair, pair_scores


@pytest.fixture
def fake_csv(tmp_path):
    path = tmp_path / "fake.csv"
    make_fake(60, seed=1).to_csv(path, index=False)
    return path


def test_identical_students_score_1_and_opposites_score_0():
    low = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1]], float)
    high = np.array([[5, 5, 5, 5, 5, 5, 5, 5, 3]], float)
    assert pair_scores(low, low)[0, 0] == pytest.approx(1.0)
    assert pair_scores(low, high)[0, 0] == pytest.approx(0.0)


def test_scores_are_symmetric_and_between_0_and_1(fake_csv):
    cohort, _ = clean(encode(load_responses(fake_csv)))
    C = pair_scores(feature_matrix(cohort))
    assert np.allclose(C, C.T)
    assert C.min() >= 0 and C.max() <= 1


def test_explain_pair_names_the_matching_and_differing_features():
    a = [S.PROFILES["A"][f] for f in S.FEATURE_NAMES]
    e = [S.PROFILES["E"][f] for f in S.FEATURE_NAMES]
    best, worst = explain_pair(a, e)
    assert worst[0][0] in {"bedtime", "wake-up time"}
    assert best[0][1] >= worst[0][1]


def test_cleaning_removes_each_kind_of_bad_row(fake_csv):
    cohort, log = clean(encode(load_responses(fake_csv)))
    removed = {name: n for name, n, _ in log}
    assert removed["Did not consent"] == 1
    assert removed["Failed attention check"] == 3
    assert removed["Duplicate submission"] == 1
    assert removed["Inconsistent tidiness answers"] >= 3
    assert cohort["consent"].eq(S.CONSENT_YES).all()


def test_greedy_takes_the_best_pair_first():
    W = np.array([[0, .9, .1, .1],
                  [.9, 0, .1, .1],
                  [.1, .1, 0, .5],
                  [.1, .1, .5, 0]])
    m = greedy_pairs([0, 1, 2, 3], W, n_pairs=2)
    assert sorted(m.pairs) == [(0, 1), (2, 3)]


def test_approach_a_is_valid_same_gender_and_places_everyone(fake_csv):
    cohort, _ = clean(encode(load_responses(fake_csv)))
    m = match_a(cohort)
    check_valid(m, cohort)
    # an odd-sized gender pool leaves exactly one single
    for g in S.GENDERS_POOLABLE:
        size = int((cohort["gender"] == g).sum())
        singles = sum(cohort["gender"].iloc[i] == g for i in m.singles)
        assert singles == size % 2


def test_single_rooms_are_respected(fake_csv):
    cohort, _ = clean(encode(load_responses(fake_csv)))
    m = match_a(cohort, single_rooms={"Male": 3, "Female": 2})
    check_valid(m, cohort)
    male_singles = sum(cohort["gender"].iloc[i] == "Male" for i in m.singles)
    n_male = int((cohort["gender"] == "Male").sum())
    assert male_singles == 3 + (n_male - 3) % 2


def test_profiles_are_encoded_in_range():
    P = profile_matrix()
    assert P.shape == (5, 9)
    for k, name in enumerate(S.FEATURE_NAMES):
        lo, hi = S.FEATURES[name][2], S.FEATURES[name][3]
        assert ((P[:, k] >= lo) & (P[:, k] <= hi)).all()
