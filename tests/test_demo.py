"""Tests for the demo app helpers. Streamlit is not needed for any of them."""

import importlib
import sys

import pytest

from roommate import schema as S
from roommate.demo_app import (PAIR_COLUMNS, compare_methods, load_cohort, recommend,
                               split_single_rooms)
from roommate.fake import make_fake


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "fake.csv"
    make_fake(60, seed=3).to_csv(path, index=False)
    return load_cohort(path)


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
