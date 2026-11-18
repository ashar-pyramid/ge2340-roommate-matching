"""The per-step counts that the report quotes (PLAN.md section 1)."""

from roommate import progress


def test_records_resets_and_writes_csv(tmp_path):
    progress.reset()
    assert progress.entries() == []

    progress.record("load responses", rows=10)
    progress.record("match C", pairs=4, singles=1)

    entries = progress.entries()
    assert [e["step"] for e in entries] == ["load responses", "match C"]
    assert entries[0]["rows"] == 10
    assert entries[1]["singles"] == 1

    table = progress.format_table()
    assert "load responses" in table and "match C" in table

    path = progress.write_csv(tmp_path / "sub" / "progress.csv")
    text = path.read_text(encoding="utf-8")
    assert "rows" in text and "pairs" in text and "singles" in text

    progress.reset()
    assert progress.entries() == []


def test_pipeline_steps_are_recorded_by_the_code(tmp_path):
    from roommate.approach_a import match_a
    from roommate.clean import clean
    from roommate.fake import make_fake
    from roommate.load import encode, load_responses

    csv = tmp_path / "fake.csv"
    make_fake(30, seed=9).to_csv(csv, index=False)
    progress.reset()
    cohort, _ = clean(encode(load_responses(csv)))
    match_a(cohort)

    steps = [e["step"] for e in progress.entries()]
    for expected in ("load responses", "encode answers", "clean", "pair scores", "match A"):
        assert expected in steps
