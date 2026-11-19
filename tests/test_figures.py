"""Tests for roommate/figures.py: all thirteen figures, the threshold override and the CLI."""

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from roommate import figures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAKE_RESULTS = PROJECT_ROOT / "results" / "fake"

EXPECTED_STEMS = [
    "F1_workflow", "F2_who_answered", "F3_lifestyle_spread", "F4_main_comparison",
    "F5_pair_scores", "F6_ratings", "F7_ablations", "F8_speed", "F9_matching",
    "F10_clusters", "F11_learned_weights", "F12_roommate_types", "F13_unusual_responses",
]


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """Draw all thirteen figures once from a copy of results/fake (module scoped)."""
    root = tmp_path_factory.mktemp("figures")
    results = _copy_fake_results(root / "results")
    out = root / "figures"
    paths = figures.draw_all(results, out)
    return paths, out


def _copy_fake_results(target):
    """Copy results/fake to target, replacing a stale copy from an earlier test run."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(FAKE_RESULTS, target)
    return target


def test_draw_all_saves_13_png_and_one_combined_pdf(drawn):
    paths, out = drawn

    pngs = [path for path in paths if path.suffix == ".png"]
    pdfs = [path for path in paths if path.suffix == ".pdf"]
    assert len(paths) == 14
    assert len(pngs) == 13
    assert len(pdfs) == 1
    assert pdfs[0].name == "all_figures.pdf"
    assert {path.stem for path in pngs} == set(EXPECTED_STEMS)

    for name in EXPECTED_STEMS:
        path = out / f"{name}.png"
        assert path.exists(), path
        assert path.stat().st_size > 0, path
    combined = out / "all_figures.pdf"
    assert combined.read_bytes()[:5] == b"%PDF-"
    assert combined.stat().st_size > 0

    assert {path.parent for path in paths} == {out}


def test_missing_ai_tables_still_draw_placeholders(tmp_path):
    """A results folder from the old pipeline may lack the AI-extension tables."""
    results = _copy_fake_results(tmp_path / "results")
    for name in ("learned_weights.csv", "learned_cv.csv", "roommate_types.csv", "unusual.csv"):
        (results / name).unlink(missing_ok=True)

    out = tmp_path / "figures"
    out.mkdir()
    (out / "F1_workflow.pdf").write_bytes(b"stale per-figure PDF")  # from an older run

    paths = figures.draw_all(results, out)

    assert len(paths) == 14
    assert not (out / "F1_workflow.pdf").exists()  # old per-figure PDF removed
    assert (out / "all_figures.pdf").is_file()
    for stem in ("F11_learned_weights", "F12_roommate_types", "F13_unusual_responses"):
        assert (out / f"{stem}.png").stat().st_size > 0


def test_apply_threshold_recomputes_threshold_dependent_measures():
    frame = pd.DataFrame({"method": ["A (greedy)"],
                          "mean_score": [0.0], "lowest_score": [0.0], "share_good": [0.0]})
    per_pair = pd.DataFrame({"method": ["A (greedy)"] * 3, "c_score": [0.5, 0.8, 0.9]})

    out = figures.apply_threshold(frame, per_pair, 0.7, "method")

    assert out.loc[0, "mean_score"] == pytest.approx(0.7333333, abs=1e-4)
    assert out.loc[0, "lowest_score"] == pytest.approx(0.5)
    assert out.loc[0, "share_good"] == pytest.approx(2 / 3)
    # A row with no saved pairs is left untouched.
    missing = figures.apply_threshold(frame, per_pair[per_pair["method"] == "B"], 0.7, "method")
    assert missing.loc[0, "share_good"] == 0.0


def test_missing_results_folder_raises_system_exit(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        figures.draw_all(tmp_path / "results", tmp_path / "figures")

    message = str(excinfo.value)
    assert "No results in" in message
    assert "roommate.evaluate" in message
    assert "--tag" in message


def test_main_runs_with_results_and_out_overrides(tmp_path, monkeypatch, capsys):
    results = _copy_fake_results(tmp_path / "results")
    out = tmp_path / "figures"
    if out.exists():
        shutil.rmtree(out)
    monkeypatch.setattr(
        sys, "argv",
        ["roommate.figures", "--results", str(results), "--out", str(out), "--threshold", "0.6"],
    )

    figures.main()

    assert len(list(out.glob("*.png"))) == 13
    assert len(list(out.glob("*.pdf"))) == 1
    assert "Wrote 14 files" in capsys.readouterr().out
