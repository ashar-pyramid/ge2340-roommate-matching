"""Exercise every command line flag in one go, on practice data, in a temporary folder.

Usage (from the repository root):
    .venv\\Scripts\\python.exe scripts\\check_all_flags.py     # Windows
    .venv/bin/python scripts/check_all_flags.py               # macOS / Linux

It runs:
- roommate.fake        --n --seed --out
- roommate.run         --method A/B/C, --threshold, --show, --single-rooms, --no-text, --log
- roommate.evaluate    --tag --sizes --threshold --single-rooms --figures,
                       and the AI switches --no-ai / --no-learned / --no-anomaly / --no-types
- roommate.figures     --tag --results --out --threshold
- roommate.delete_data --root (dry run, then --yes)
- roommate.text        --help (the --download flag is listed but not run: it needs the network)
- pytest               the whole test suite

Everything is written to a temporary folder, so the repository is not modified by
the pipeline checks. Prints PASS/FAIL per check and exits non-zero if one fails.

The pytest step needs the practice results the test suite reads (results/fake); if
they are missing, run the README "Full run" once first.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
RESULTS = []


def call(*args, cwd):
    """Run `python -m <args>` from `cwd`; return the CompletedProcess."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return subprocess.run([PY, "-m", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def check(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"\n      {detail}"))


def expect(name, completed, must_contain=None):
    ok = completed.returncode == 0
    if ok and must_contain is not None:
        ok = must_contain in completed.stdout
    detail = (f"exit {completed.returncode}; "
              f"stdout tail: {completed.stdout[-500:]!r}; "
              f"stderr tail: {completed.stderr[-500:]!r}")
    check(name, ok, detail)
    return completed


def table_rows(path):
    """Rows of a CSV excluding the header, or -1 when the file is missing."""
    if not Path(path).is_file():
        return -1
    with open(path, newline="", encoding="utf-8") as handle:
        return len(list(csv.reader(handle))) - 1


def figure_count(directory):
    """(PNG files, PDF files) in a figure output folder."""
    path = Path(directory)
    if not path.is_dir():
        return 0, 0
    return len(list(path.glob("*.png"))), len(list(path.glob("*.pdf")))


def main():
    tmp = Path(tempfile.gettempdir()) / f"roommate_flags_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
    try:
        csv_path = tmp / "data" / "flags.csv"

        # ---------------------------------------------------------------- fake
        completed = call("roommate.fake", "--n", "30", "--seed", "3",
                         "--out", str(csv_path), cwd=tmp)
        expect("roommate.fake --n --seed --out", completed)
        check("fake data was written", csv_path.is_file() and table_rows(csv_path) > 20,
              f"rows: {table_rows(csv_path)}")

        # ------------------------------------------------------- run: A/B/C
        completed = call("roommate.run", str(csv_path), "--method", "A",
                         "--threshold", "0.6", "--show", "4", cwd=tmp)
        expect("roommate.run --method A --threshold --show", completed, "Approach A")
        check("run A uses the requested threshold and logs steps",
              "share >= 0.6" in completed.stdout and "Per-step counts" in completed.stdout,
              completed.stdout[-500:])

        log_b = tmp / "run_b.csv"
        completed = call("roommate.run", str(csv_path), "--method", "B",
                         "--single-rooms", "Male=1,Female=1", "--log", str(log_b), cwd=tmp)
        expect("roommate.run --method B --single-rooms --log", completed, "Approach B")
        check("run B wrote the per-step log",
              log_b.is_file() and "match B" in log_b.read_text(encoding="utf-8"),
              f"log exists: {log_b.is_file()}")

        completed = call("roommate.run", str(csv_path), "--method", "C",
                         "--no-text", "--show", "2", cwd=tmp)
        expect("roommate.run --method C --no-text", completed, "Text term: off")

        log_c = tmp / "run_c.csv"
        completed = call("roommate.run", str(csv_path), "--method", "C",
                         "--single-rooms", "Male=2,Female=1", "--threshold", "0.5",
                         "--log", str(log_c), cwd=tmp)
        expect("roommate.run --method C (text) --single-rooms --threshold --log",
               completed, "Text term: on")
        check("run C logged the text scores",
              log_c.is_file() and "text scores" in log_c.read_text(encoding="utf-8"),
              f"log exists: {log_c.is_file()}")

        # ------------------------------------- evaluate: every flag, AI on
        completed = call("roommate.evaluate", str(csv_path), "--tag", "full",
                         "--sizes", "40", "--threshold", "0.6",
                         "--single-rooms", "Male=1,Female=1", "--figures", cwd=tmp)
        expect("roommate.evaluate --tag --sizes --threshold --single-rooms --figures",
               completed, "AI additions: text=on, learned=on, anomaly=on, types=on")
        full = tmp / "results" / "full"
        expected_tables = [
            "cleaning.csv", "main_comparison.csv", "ablations.csv", "ablation_pairs.csv",
            "learned_weights.csv", "learned_cv.csv", "unusual.csv", "roommate_types.csv",
            "ratings_long.csv", "by_stay.csv", "worst_pairs.csv", "simulated.csv",
            "cohort.csv", "pairs.csv", "clusters.csv", "progress.csv", "summary.json",
        ]
        missing = [name for name in expected_tables if not (full / name).is_file()]
        check("evaluate with AI on wrote all tables", not missing, str(missing))

        if (full / "summary.json").is_file():
            summary = json.loads((full / "summary.json").read_text(encoding="utf-8"))
        else:
            summary = {}
        check("evaluate recorded the threshold and single rooms",
              summary.get("threshold") == 0.6
              and summary.get("single_rooms") == {"Male": 1, "Female": 1},
              json.dumps({k: summary.get(k) for k in ("threshold", "single_rooms")}))
        check("evaluate recorded all four AI additions on",
              summary.get("ai") == {"text": True, "learned": True,
                                    "anomaly": True, "types": True},
              json.dumps(summary.get("ai")))
        check("evaluate added the C (learned weights) row",
              summary.get("methods") == ["A (greedy)", "B (K-Means + greedy)",
                                         "C (max-weight matching)", "C (learned weights)"],
              json.dumps(summary.get("methods")))
        pngs, pdfs = figure_count(tmp / "figures" / "full")
        check("evaluate --figures wrote 13 PNGs and one combined PDF",
              (pngs, pdfs) == (13, 1), f"png: {pngs}, pdf: {pdfs}")

        # ------------------------------------ evaluate: --no-ai (baseline)
        completed = call("roommate.evaluate", str(csv_path), "--tag", "noai",
                         "--sizes", "40", "--no-ai", cwd=tmp)
        expect("roommate.evaluate --no-ai", completed,
               "AI additions: text=off, learned=off, anomaly=off, types=off")
        noai = tmp / "results" / "noai"
        skipped = [name for name in ("learned_weights.csv", "learned_cv.csv",
                                     "unusual.csv", "roommate_types.csv")
                   if (noai / name).exists()]
        check("--no-ai skipped the AI tables", not skipped, str(skipped))
        noai_summary = json.loads((noai / "summary.json").read_text(encoding="utf-8"))
        check("--no-ai baseline rows and text off",
              noai_summary.get("ai") == {"text": False, "learned": False,
                                         "anomaly": False, "types": False}
              and noai_summary.get("text_method") == "off"
              and table_rows(noai / "main_comparison.csv") == 3
              and table_rows(noai / "ablations.csv") == 2,
              f"ai: {noai_summary.get('ai')}, text_method: {noai_summary.get('text_method')}, "
              f"main rows: {table_rows(noai / 'main_comparison.csv')}, "
              f"ablation rows: {table_rows(noai / 'ablations.csv')}")

        # ------------------------- evaluate: individual --no-* (text stays on)
        completed = call("roommate.evaluate", str(csv_path), "--tag", "partial",
                         "--sizes", "40", "--no-learned", "--no-anomaly",
                         "--no-types", cwd=tmp)
        expect("roommate.evaluate --no-learned --no-anomaly --no-types", completed,
               "AI additions: text=on, learned=off, anomaly=off, types=off")
        partial = tmp / "results" / "partial"
        partial_summary = json.loads((partial / "summary.json").read_text(encoding="utf-8"))
        skipped = [name for name in ("learned_weights.csv", "unusual.csv",
                                     "roommate_types.csv") if (partial / name).exists()]
        check("individual --no-* switches skip only their own output",
              not skipped
              and partial_summary.get("text_method") != "off"
              and table_rows(partial / "main_comparison.csv") == 3
              and table_rows(partial / "ablations.csv") == 4,
              f"unexpected: {skipped}, text_method: {partial_summary.get('text_method')}, "
              f"main rows: {table_rows(partial / 'main_comparison.csv')}, "
              f"ablation rows: {table_rows(partial / 'ablations.csv')}")

        # ------------------------ figures: --tag --results --out --threshold
        completed = call("roommate.figures", "--tag", "full",
                         "--results", str(full), "--out", str(tmp / "figures" / "redrawn"),
                         "--threshold", "0.8", cwd=tmp)
        expect("roommate.figures --tag --results --out --threshold", completed, "Wrote 14 files")
        pngs, pdfs = figure_count(tmp / "figures" / "redrawn")
        check("figures redraw wrote 13 PNGs and one combined PDF with the new threshold",
              (pngs, pdfs) == (13, 1), f"png: {pngs}, pdf: {pdfs}")

        # -------------------------------------- delete_data --root (dry/--yes)
        (tmp / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (tmp / "data" / "raw" / "real.csv").write_text("secret", encoding="utf-8")
        (tmp / "data" / "fake").mkdir(parents=True, exist_ok=True)
        (tmp / "data" / "fake" / "practice.csv").write_text("practice", encoding="utf-8")
        (tmp / "results" / "real").mkdir(parents=True, exist_ok=True)
        (tmp / "results" / "real" / "table.csv").write_text("x", encoding="utf-8")

        completed = call("roommate.delete_data", "--root", str(tmp), cwd=tmp)
        expect("roommate.delete_data --root (dry run)", completed, "would delete")
        check("delete_data dry run kept the data",
              (tmp / "data" / "raw" / "real.csv").is_file(), "data/raw was removed")

        completed = call("roommate.delete_data", "--root", str(tmp), "--yes", cwd=tmp)
        expect("roommate.delete_data --root --yes", completed, "Done.")
        check("delete_data --yes removed real data and kept the practice data",
              not (tmp / "data" / "raw").exists()
              and not (tmp / "results" / "real").exists()
              and (tmp / "data" / "fake" / "practice.csv").is_file(),
              "unexpected deletion result")

        # ---------------------------------------- text module and pytest suite
        completed = call("roommate.text", "--help", cwd=tmp)
        expect("roommate.text --help", completed, "--download")
        check("text --download flag exists (not run: needs the network)",
              "--download" in completed.stdout, completed.stdout[-400:])

        if (REPO / "results" / "fake").is_dir():
            completed = call("pytest", "-q", "-p", "no:cacheprovider", cwd=REPO)
            expect("pytest test suite", completed)
            check("pytest reports a passing suite", "passed" in completed.stdout,
                  completed.stdout[-500:])
        else:
            print("SKIP  pytest: run the README 'Full run' once so results/fake exists")

        failed = [name for name, ok in RESULTS if not ok]
        print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
