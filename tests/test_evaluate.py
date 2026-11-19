"""Extra evaluation tables that the figure script (roommate/figures.py) reads, and the
optional AI-additions switches on the evaluation command line."""

import json

import pandas as pd

from roommate import evaluate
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


def test_ai_additions_are_on_by_default():
    args = evaluate.build_parser().parse_args(["responses.csv"])
    assert evaluate.ai_settings(args) == {"text": True, "learned": True,
                                          "anomaly": True, "types": True}


def test_no_ai_switches_every_ai_addition_off():
    args = evaluate.build_parser().parse_args(["responses.csv", "--no-ai"])
    assert evaluate.ai_settings(args) == {"text": False, "learned": False,
                                          "anomaly": False, "types": False}
    assert list(evaluate.ablation_settings(False)) == ["C full", "C without stay weighting"]
    assert all(kw["use_text"] is False for kw in evaluate.ablation_settings(False).values())


def test_individual_no_flags_only_switch_their_own_addition():
    args = evaluate.build_parser().parse_args(
        ["responses.csv", "--no-learned", "--no-text"])
    settings = evaluate.ai_settings(args)
    assert settings["learned"] is False and settings["text"] is False
    assert settings["anomaly"] is True and settings["types"] is True


def test_evaluate_no_ai_writes_a_baseline_run(tmp_path, monkeypatch):
    csv = tmp_path / "fake.csv"
    make_fake(50, seed=13).to_csv(csv, index=False)
    monkeypatch.chdir(tmp_path)

    evaluate.main([str(csv), "--tag", "baseline", "--sizes", "60", "--no-ai"])

    out = tmp_path / "results" / "baseline"
    for name in ("main_comparison.csv", "ablations.csv", "summary.json", "pairs.csv"):
        assert (out / name).exists(), name
    for name in ("learned_weights.csv", "learned_cv.csv", "unusual.csv", "roommate_types.csv"):
        assert not (out / name).exists(), name

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["ai"] == {"text": False, "learned": False,
                             "anomaly": False, "types": False}
    assert summary["text_method"] == "off"
    assert summary["learned"] is None
    assert summary["unusual"] is None
    assert summary["roommate_types"] is None

    main = pd.read_csv(out / "main_comparison.csv")
    assert list(main["method"]) == ["A (greedy)", "B (K-Means + greedy)",
                                    "C (max-weight matching)"]
    ablations = pd.read_csv(out / "ablations.csv")
    assert list(ablations["setting"]) == ["C full", "C without stay weighting"]
