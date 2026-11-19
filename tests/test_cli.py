"""Command line helpers: the single-room option and the run command."""

import pytest

from roommate import run
from roommate.fake import make_fake
from roommate.matching import parse_single_rooms


def test_parse_single_rooms_accepts_aliases_and_repeats():
    assert parse_single_rooms("") == {}
    assert parse_single_rooms("Male=3,Female=2") == {"Male": 3, "Female": 2}
    assert parse_single_rooms("m=1, f=4") == {"Male": 1, "Female": 4}
    assert parse_single_rooms("Male=2,Male=1") == {"Male": 3}


@pytest.mark.parametrize("spec", ["Male", "Other=1", "Male=two", "Male=-1", ""])
def test_parse_single_rooms_rejects_bad_specs(spec):
    if spec == "":
        assert parse_single_rooms(spec) == {}
    else:
        with pytest.raises(ValueError):
            parse_single_rooms(spec)


def test_run_cli_accepts_single_rooms_and_saves_the_log(tmp_path, capsys, monkeypatch):
    csv = tmp_path / "fake.csv"
    make_fake(50, seed=7).to_csv(csv, index=False)
    log = tmp_path / "progress.csv"
    monkeypatch.setattr("sys.argv", [
        "roommate.run", str(csv), "--method", "C",
        "--single-rooms", "Male=2,Female=1", "--show", "4", "--log", str(log),
    ])

    run.main()
    printed = capsys.readouterr().out
    assert "Per-step counts" in printed
    assert "Single rooms" in printed or "singles 0" in printed
    assert log.exists()
    assert "match C" in log.read_text()


def test_run_cli_can_skip_the_text_term(tmp_path, capsys, monkeypatch):
    csv = tmp_path / "fake.csv"
    make_fake(40, seed=8).to_csv(csv, index=False)
    monkeypatch.setattr("sys.argv", [
        "roommate.run", str(csv), "--method", "C", "--no-text", "--show", "2",
    ])

    run.main()
    printed = capsys.readouterr().out
    assert "Text term: off" in printed
    assert "Per-step counts" in printed
