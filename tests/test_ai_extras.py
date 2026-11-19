import numpy as np
import pandas as pd
import pytest

from roommate import schema as S
from roommate.anomaly import agreement, flag_unusual
from roommate.approach_c import match_c
from roommate.clean import clean
from roommate.fake import make_fake
from roommate.learn import fit_weights, learn, rating_examples
from roommate.load import encode, load_responses
from roommate.matching import check_valid
from roommate.roommate_types import roommate_types


@pytest.fixture(scope="module")
def encoded(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "fake.csv"
    make_fake(120, seed=3).to_csv(path, index=False)
    return encode(load_responses(path))


@pytest.fixture(scope="module")
def cohort(encoded):
    return clean(encoded)[0]


def test_fit_weights_recovers_a_known_rule():
    rng = np.random.default_rng(0)
    F = rng.random((500, 9))
    true = np.array([3, 0, 1, 0, 0, 0, 2, 0, 0], float)
    y = 1 + F @ true + rng.normal(0, 0.05, 500)
    w = fit_weights(F, y)
    assert w.sum() == pytest.approx(1)
    assert (w >= 0).all()
    assert np.allclose(w, true / true.sum(), atol=0.03)


def test_learned_weights_are_valid_and_cross_validated(cohort):
    res = learn(cohort, n_boot=30)
    w = np.array(list(res["weights"].values()))
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    t = res["table"]
    assert (t["low_90"] <= t["learned_weight"] + 1e-9).all()
    assert (t["learned_weight"] <= t["high_90"] + 1e-9).all()
    assert res["cv_summary"]["folds"] == 25
    groups, F, y = rating_examples(cohort)
    assert len(y) == 5 * len(cohort)


def test_fake_ratings_point_to_the_habits_that_generated_them(cohort):
    # The fake ratings were made from bedtime, tidiness and guests, so those should stand out.
    res = learn(cohort, n_boot=10)
    top3 = set(res["table"]["question"].head(4))
    assert len(top3 & {"bedtime", "tidiness", "guests", "wake-up time", "cleaning habits"}) >= 2


def test_c_runs_with_learned_weights(cohort):
    res = learn(cohort, n_boot=10)
    check_valid(match_c(cohort, weights=res["weights"]), cohort)


def test_isolation_forest_flags_and_agreement(encoded):
    flagged = flag_unusual(encoded)
    assert len(flagged) == int((encoded["consent"] == S.CONSENT_YES).sum())
    assert flagged["unusual"].any()
    a = agreement(flagged)
    assert a["traps_also_flagged"] <= a["failed_traps"]
    assert a["flagged_unusual"] == a["traps_also_flagged"] + a["flagged_but_passed_traps"]


def test_roommate_types_cover_everyone(cohort):
    table, labels = roommate_types(cohort)
    assert table["students"].sum() == int(cohort["poolable"].sum())
    assert table["share"].sum() == pytest.approx(1)
    assert all(isinstance(d, str) and d for d in table["description"])
