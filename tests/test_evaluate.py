"""Extra evaluation tables that the figure script (roommate/figures.py) reads."""

import pandas as pd

from roommate.approach_a import match_a
from roommate.approach_b import match_b
from roommate.approach_c import match_c
from roommate.clean import clean
from roommate.evaluate import write_artifacts
from roommate.fake import make_fake
from roommate.load import encode, load_responses


def test_write_artifacts_saves_the_tables_the_figures_need(tmp_path):
    path = tmp_path / "fake.csv"
    make_fake(40, seed=11).to_csv(path, index=False)
    cohort, _ = clean(encode(load_responses(path)))
    matchings = {
        "A (greedy)": match_a(cohort),
        "B (K-Means + greedy)": match_b(cohort),
        "C (max-weight matching)": match_c(cohort),
    }

    write_artifacts(tmp_path, cohort, matchings)

    for name in ("cohort.csv", "pairs.csv", "clusters.csv"):
        assert (tmp_path / name).exists(), name

    cohort_tab = pd.read_csv(tmp_path / "cohort.csv")
    assert "text" not in cohort_tab.columns  # free text never goes into the results
    assert cohort_tab["student_id"].is_unique

    pairs = pd.read_csv(tmp_path / "pairs.csv")
    assert set(pairs["method"]) == set(matchings)
    assert {"student_a", "student_b", "gender", "c_score", "w_weight"} <= set(pairs.columns)
    assert pairs["c_score"].between(0, 1).all()

    clusters = pd.read_csv(tmp_path / "clusters.csv")
    assert {"student_id", "gender", "cluster", "pc1", "pc2"} <= set(clusters.columns)
    assert len(clusters) == int(cohort["poolable"].sum())


def test_single_rooms_flow_through_evaluate_helpers(tmp_path):
    from roommate.evaluate import summarise

    path = tmp_path / "fake.csv"
    make_fake(40, seed=12).to_csv(path, index=False)
    cohort, _ = clean(encode(load_responses(path)))
    rooms = {"Male": 2, "Female": 1}
    m = match_c(cohort, single_rooms=rooms)
    for gender, requested in rooms.items():
        n = int((cohort["gender"] == gender).sum())
        singles = sum(cohort["gender"].iloc[i] == gender for i in m.singles)
        assert singles == requested + (n - requested) % 2
    summary = summarise(m, cohort)
    assert summary["pairs"] > 0 and 0 <= summary["mean_score"] <= 1
