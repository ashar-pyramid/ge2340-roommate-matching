"""Tests for roommate/figures.py: all ten figures and the command line."""

import shutil
import sys
from pathlib import Path

import pytest

from roommate import figures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAKE_RESULTS = PROJECT_ROOT / "results" / "fake"

EXPECTED_STEMS = [
    "F1_workflow", "F2_who_answered", "F3_lifestyle_spread", "F4_main_comparison",
    "F5_pair_scores", "F6_ratings", "F7_ablations", "F8_speed", "F9_matching",
    "F10_clusters",
]


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """Draw all ten figures once from a copy of results/fake (module scoped)."""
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


def test_draw_all_saves_10_png_and_10_pdf(drawn):
    paths, out = drawn

    assert len(paths) == 20
    assert len({path.stem for path in paths}) == 10
    assert sum(path.suffix == ".png" for path in paths) == 10
    assert sum(path.suffix == ".pdf" for path in paths) == 10

    for name in EXPECTED_STEMS:
        for ext in (".png", ".pdf"):
            path = out / f"{name}{ext}"
            assert path.exists(), path
            assert path.stat().st_size > 0, path

    assert {path.parent for path in paths} == {out}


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
        sys, "argv", ["roommate.figures", "--results", str(results), "--out", str(out)]
    )

    figures.main()

    assert len(list(out.glob("*.png"))) == 10
    assert len(list(out.glob("*.pdf"))) == 10
    assert "Wrote 20 files" in capsys.readouterr().out
