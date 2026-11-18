"""The data-deletion helper described in docs/DATA_DELETION.md."""

from roommate.delete_data import delete_targets


def _make_project(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "responses.csv").write_text("secret", encoding="utf-8")
    (tmp_path / "data" / "clean").mkdir(parents=True)
    (tmp_path / "data" / "clean" / "clean.csv").write_text("secret", encoding="utf-8")
    (tmp_path / "results" / "real").mkdir(parents=True)
    (tmp_path / "results" / "real" / "summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "fake").mkdir(parents=True)
    (tmp_path / "data" / "fake" / "fake_responses.csv").write_text("practice", encoding="utf-8")


def test_dry_run_does_not_delete_anything(tmp_path):
    _make_project(tmp_path)
    actions = delete_targets(tmp_path, dry_run=True)
    assert all(action != "deleted" for action, _ in actions)
    assert (tmp_path / "data" / "raw" / "responses.csv").exists()


def test_delete_removes_real_data_and_keeps_fake_data(tmp_path):
    _make_project(tmp_path)
    actions = delete_targets(tmp_path, dry_run=False)
    assert ("deleted", str(tmp_path / "data" / "raw")) in actions
    assert not (tmp_path / "data" / "raw").exists()
    assert not (tmp_path / "results" / "real").exists()
    assert (tmp_path / "data" / "fake" / "fake_responses.csv").exists()


def test_absent_folders_are_reported_not_errors(tmp_path):
    actions = delete_targets(tmp_path, dry_run=False)
    assert {action for action, _ in actions} == {"absent"}
