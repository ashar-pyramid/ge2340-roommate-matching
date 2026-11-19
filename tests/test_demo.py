"""Tests for the demo app helpers. Streamlit is not needed for any of them."""

import importlib
import sys

import numpy as np
import pytest

from roommate import schema as S
from roommate.demo_app import (PAIR_COLUMNS, compare_methods, learned_weights, load_cohort,
                               load_encoded, recommend, roommate_type_table, split_single_rooms,
                               unusual_report)
from roommate.fake import make_fake
from roommate.learn import learn


@pytest.fixture(scope="module")
def demo_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "fake.csv"
    make_fake(60, seed=3).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def cohort(demo_csv):
    return load_cohort(demo_csv)


@pytest.fixture(scope="module")
def encoded(demo_csv):
    return load_encoded(demo_csv)


@pytest.fixture(scope="module")
def weights(cohort):
    """Real learned weights, with few bootstrap refits so the tests stay fast."""
    return learn(cohort, n_boot=10)["weights"]


def test_module_imports_when_streamlit_is_missing(monkeypatch):
    import roommate.demo_app as demo

    monkeypatch.setitem(sys.modules, "streamlit", None)  # makes "import streamlit" fail
    reloaded = importlib.reload(demo)
    assert reloaded.st is None
    assert hasattr(reloaded, "recommend")


def test_load_cohort_returns_cleaned_encoded_rows(cohort):
    assert len(cohort) > 0
    assert cohort["consent"].eq(S.CONSENT_YES).all()
    assert cohort["poolable"].isin([True, False]).all()
    for name in S.FEATURE_NAMES:
        low, high = S.FEATURES[name][2], S.FEATURES[name][3]
        assert cohort[name].between(low, high).all()


def test_load_encoded_returns_rows_before_cleaning(encoded, cohort):
    assert "consent" in encoded.columns
    assert len(encoded) > len(cohort)  # cleaning removes bad rows, encoding keeps them
    assert encoded["consent"].eq(S.CONSENT_YES).any()
    assert not encoded["consent"].eq(S.CONSENT_YES).all()  # the non-consent row is still here
    assert "poolable" not in encoded.columns  # added only by cleaning
    for name in S.FEATURE_NAMES + ["attention", "messy_ok", "rating_A"]:
        assert name in encoded.columns


def test_split_single_rooms_sums_and_respects_pool_sizes(cohort):
    sizes = cohort[cohort["poolable"]]["gender"].value_counts().to_dict()
    total = int(sum(sizes.get(g, 0) for g in S.GENDERS_POOLABLE))
    for requested in (0, 1, 3, 5, 10):
        split = split_single_rooms(cohort, requested)
        assert sum(split.values()) == min(requested, total)
        for gender, count in split.items():
            assert 0 <= count <= sizes.get(gender, 0)
    assert sum(split_single_rooms(cohort, 10 ** 6).values()) == total
    assert sum(split_single_rooms(cohort, -5).values()) == 0


def test_split_single_rooms_is_even_when_pools_are_large(cohort):
    split = split_single_rooms(cohort, 4)  # both gender pools have more than 4 students
    assert sorted(split.values()) == [2, 2]
    split = split_single_rooms(cohort, 5)
    assert sorted(split.values()) == [2, 3]


def test_learned_weights_returns_a_valid_learn_result(cohort, monkeypatch):
    import roommate.demo_app as demo

    asked = {}

    def fake_learn(cohort, n_boot=300):
        asked["n_boot"] = n_boot
        return learn(cohort, n_boot=5)  # few refits: the same logic, just faster

    monkeypatch.setattr(demo, "learn", fake_learn)
    result = demo.learned_weights(cohort)

    assert asked["n_boot"] == 100  # the demo asks for fewer refits than the report
    assert set(result["weights"]) == set(S.FEATURE_NAMES)
    learned = np.array(list(result["weights"].values()))
    assert learned.sum() == pytest.approx(1.0)
    assert (learned >= 0).all()

    table = result["table"]
    assert list(table.columns) == ["question", "learned_weight", "low_90", "high_90",
                                   "equal_weight"]
    assert table["learned_weight"].is_monotonic_decreasing
    assert (table["low_90"] <= table["learned_weight"] + 1e-9).all()
    assert (table["learned_weight"] <= table["high_90"] + 1e-9).all()

    assert set(result["cv_summary"]) == {"spearman_learned_mean", "spearman_equal_mean",
                                         "learned_better_share", "folds"}
    assert result["cv_summary"]["folds"] > 0


@pytest.mark.parametrize("method", ["A", "B"])
def test_recommend_ignores_weights_for_a_and_b(cohort, weights, method):
    single_rooms = split_single_rooms(cohort, 4)
    plain, plain_summary = recommend(cohort, method=method, single_rooms=single_rooms)
    weighted, weighted_summary = recommend(cohort, method=method, single_rooms=single_rooms,
                                           weights=weights)
    assert plain.equals(weighted)
    assert plain_summary["mean_score"] == weighted_summary["mean_score"]


def test_recommend_with_learned_weights_gives_valid_pairs(cohort, weights):
    single_rooms = split_single_rooms(cohort, 4)
    pairs, summary = recommend(cohort, method="C", single_rooms=single_rooms, weights=weights)

    assert list(pairs.columns) == PAIR_COLUMNS
    assert summary["method"] == "C"
    assert summary["pairs"] == len(pairs) > 0
    assert pairs["score"].between(0.0, 1.0).all()
    genders = cohort.set_index("student_id")["gender"]
    assert (pairs["student_a"].map(genders) == pairs["student_b"].map(genders)).all()
    placed = list(pairs["student_a"]) + list(pairs["student_b"])
    assert len(placed) == len(set(placed))


def test_recommend_without_text_term_gives_valid_pairs(cohort):
    single_rooms = split_single_rooms(cohort, 4)
    pairs, summary = recommend(cohort, method="C", single_rooms=single_rooms, use_text=False)

    assert summary["pairs"] == len(pairs) > 0
    assert pairs["score"].between(0.0, 1.0).all()
    genders = cohort.set_index("student_id")["gender"]
    assert (pairs["student_a"].map(genders) == pairs["student_b"].map(genders)).all()
    placed = list(pairs["student_a"]) + list(pairs["student_b"])
    assert len(placed) == len(set(placed))


def test_compare_methods_can_switch_the_text_term_off(cohort):
    pool_size = int(cohort["poolable"].sum())
    table = compare_methods(cohort, single_rooms=split_single_rooms(cohort, 2), use_text=False)

    assert list(table["method"]) == ["A", "B", "C"]
    assert (2 * table["pairs"] + table["singles"] == pool_size).all()


def test_text_switch_does_not_change_a_or_b(cohort):
    single_rooms = split_single_rooms(cohort, 3)
    on = compare_methods(cohort, single_rooms=single_rooms, use_text=True)
    off = compare_methods(cohort, single_rooms=single_rooms, use_text=False)
    for method in ["A", "B"]:
        row_on = on[on["method"] == method].iloc[0]
        row_off = off[off["method"] == method].iloc[0]
        assert row_on["pairs"] == row_off["pairs"]
        assert row_on["mean_score"] == pytest.approx(row_off["mean_score"])


def test_learned_weights_row_respects_the_text_switch(cohort, weights):
    table = compare_methods(cohort, single_rooms=split_single_rooms(cohort, 2),
                            weights=weights, use_text=False)
    assert list(table["method"]) == ["A", "B", "C", "C (learned weights)"]


@pytest.mark.parametrize("method", ["A", "B", "C"])
def test_recommend_gives_valid_scored_pairs(cohort, method):
    single_rooms = split_single_rooms(cohort, 4)
    pairs, summary = recommend(cohort, method=method, single_rooms=single_rooms)

    assert list(pairs.columns) == PAIR_COLUMNS
    assert summary["method"] == method
    assert summary["pairs"] == len(pairs) > 0
    assert summary["singles"] >= sum(single_rooms.values())
    assert pairs["score"].between(0.0, 1.0).all()
    assert pairs["score"].is_monotonic_decreasing
    assert pairs["match_on"].str.len().gt(0).all()
    assert pairs["differ_on"].str.len().gt(0).all()

    genders = cohort.set_index("student_id")["gender"]
    assert (pairs["student_a"].map(genders) == pairs["student_b"].map(genders)).all()
    assert (pairs["gender"] == pairs["student_a"].map(genders)).all()
    placed = list(pairs["student_a"]) + list(pairs["student_b"])
    assert len(placed) == len(set(placed))


def test_recommend_rejects_an_unknown_method(cohort):
    with pytest.raises(ValueError):
        recommend(cohort, method="D")


def test_compare_methods_has_three_plausible_rows(cohort):
    pool_size = int(cohort["poolable"].sum())
    table = compare_methods(cohort, single_rooms=split_single_rooms(cohort, 4))

    assert list(table.columns) == ["method", "pairs", "singles", "mean_score",
                                   "lowest_score", "share_good", "seconds"]
    assert list(table["method"]) == ["A", "B", "C"]
    assert table["mean_score"].between(0.0, 1.0).all()
    assert (table["lowest_score"] <= table["mean_score"] + 1e-9).all()
    assert table["share_good"].between(0.0, 1.0).all()
    assert (table["seconds"] >= 0).all()
    assert (2 * table["pairs"] + table["singles"] == pool_size).all()


def test_compare_methods_with_weights_adds_a_fourth_row(cohort, weights):
    pool_size = int(cohort["poolable"].sum())
    single_rooms = split_single_rooms(cohort, 4)
    plain = compare_methods(cohort, single_rooms=single_rooms)
    table = compare_methods(cohort, single_rooms=single_rooms, weights=weights)

    assert len(plain) == 3  # unchanged default behaviour
    assert list(table.columns) == list(plain.columns)
    assert list(table["method"]) == ["A", "B", "C", "C (learned weights)"]
    assert (2 * table["pairs"] + table["singles"] == pool_size).all()


def test_roommate_type_table_covers_the_poolable_students(cohort):
    table = roommate_type_table(cohort)

    assert table["students"].sum() == int(cohort["poolable"].sum())
    assert table["share"].sum() == pytest.approx(1.0)
    for column in ["type", "students", "share", "description"] + S.FEATURE_NAMES:
        assert column in table.columns
    assert table["description"].str.len().gt(0).all()


def test_unusual_report_covers_consented_responses(encoded):
    flagged, agree = unusual_report(encoded)

    consented = encoded[encoded["consent"] == S.CONSENT_YES]
    assert len(flagged) == len(consented) > 0
    assert sorted(flagged["student_id"]) == sorted(consented["student_id"])
    assert list(flagged.columns) == ["student_id", "anomaly_score", "unusual", "failed_trap"]
    assert flagged["unusual"].dtype == bool
    assert flagged["anomaly_score"].notna().all()

    assert set(agree) == {"responses", "flagged_unusual", "failed_traps", "traps_also_flagged",
                          "flagged_but_passed_traps", "share_of_trap_failures_caught"}
    assert agree["responses"] == len(flagged)
    assert agree["flagged_unusual"] == int(flagged["unusual"].sum())
    assert agree["failed_traps"] == int(flagged["failed_trap"].sum())
    assert (agree["traps_also_flagged"] + agree["flagged_but_passed_traps"]
            == agree["flagged_unusual"])
