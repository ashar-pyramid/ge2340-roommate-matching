# Not Done / Gap Analysis

Status checked on **18 Nov 2026**, updated after the evening implementation pass
(see "What changed in this pass" at the end).

Sources reviewed: the three PDFs in `planning/` (Phase 2 plan, 17 Nov progress update, code overview), `README.md`, `PLAN.md`, `survey/questions.md`, `survey/CHANGES.md`, `survey/form_fixes.gs`, all files in `roommate/` and `tests/`, `Phase1_Template.tex`, and the new `figures/fake/` output.

## Bottom line

The code and output layer are complete: A/B/C matching, cleaning with free-text anonymisation, scoring, text scores, the full evaluation, figures F1-F10, the demo app, per-step logs, single-room options on both commands, a data-deletion script, and 52 passing tests. On fake data the whole pipeline runs end-to-end, including one-command figure redraw.

What is still missing is **not code**: the survey must close (23 Nov) so the real data can be run (24-25 Nov), the repository must be made public, and the Phase 2 report, slides, video and contribution statement must be produced.

## Done and verified

- [x] Survey form fixed (22 changes) and ethics approved by the TA.
- [x] Fake data generator (`roommate/fake.py`).
- [x] Loading, encoding and cleaning (`roommate/load.py`, `roommate/clean.py`).
- [x] Free-text anonymisation: names, emails, links, phone numbers, student IDs and handles replaced with placeholders before scoring (`roommate/clean.py` `redact_pii`), with a test.
- [x] Pair score and explanations (`roommate/scoring.py`).
- [x] Approach A: greedy pairing (`roommate/approach_a.py`).
- [x] Approach B: K-Means + greedy pairing (`roommate/approach_b.py`).
- [x] Approach C: maximum-weight matching (`roommate/approach_c.py`).
- [x] Text embeddings with TF-IDF fallback (`roommate/text.py`).
- [x] Evaluation: main comparison, ablations, ratings check, by-stay table, worst pairs, simulated cohorts and runtime (`roommate/evaluate.py`).
- [x] **Figures F1-F10** from one command: `python -m roommate.figures --tag fake` writes PNG (slides) and PDF (report) for all ten promised figures under `figures/fake/` (`roommate/figures.py`; `roommate.evaluate --figures` draws them after a run).
- [x] **Demo app** (`roommate/demo_app.py`): Streamlit app with cohort path, approach A/B/C, total single rooms, threshold, pairs table with top features and an A/B/C comparison chart. Streamlit is lazily imported, so the helpers are tested without it.
- [x] **Single-room control in the CLI**: `--single-rooms "Male=3,Female=2"` on both `roommate.run` and `roommate.evaluate` (`roommate/matching.py` `parse_single_rooms`).
- [x] **Per-step logs**: loading, encoding, cleaning, pair scores, text scores and each matching method record counts (`roommate/progress.py`); `roommate.evaluate` saves `results/<tag>/progress.csv`, `roommate.run --log` saves it too.
- [x] **Tests for the previously missing pieces**: privacy redaction, CLI options, per-step counts, extra evaluation tables, figures and demo helpers. Full suite: **52 passed**.
- [x] Whole pipeline runs end-to-end on fake data; the real MiniLM model is active.

## 1. Code that is not done

Nothing from the previous gap list is still open.

| Status | Item | Evidence |
|---|---|---|
| [x] | Figures F1-F10 | `roommate/figures.py`; 10 PNG + 10 PDF in `figures/fake/`; `tests/test_figures.py` |
| [x] | Demo app | `roommate/demo_app.py`; `tests/test_demo.py` (9 cases, Streamlit not required) |
| [x] | Free-text anonymisation | `roommate/clean.py` `redact_pii` + `tests/test_privacy.py`; runs inside `clean()` before any scoring |
| [x] | Single-room control in the CLI | `--single-rooms` on `run.py` and `evaluate.py`; `tests/test_cli.py`, `tests/test_evaluate.py` |
| [x] | Per-step logs | `roommate/progress.py`, written by every step; `progress.csv` in results |
| [x] | Tests for the missing pieces | 52 tests, see `tests/` |

## 2. Project and data work that is not done

| Status | Missing item | Evidence | When |
|---|---|---|---|
| [ ] | **Run on real survey data** | Only `data/fake/` exists; there is no `data/raw/` yet. The pipeline is ready: `python -m roommate.evaluate data/raw/<file>.csv --tag real` then `python -m roommate.figures --tag real`. | Survey closes 23 Nov; run 24-25 Nov |
| [ ] | **Roles and ownership** | The 17 Nov progress PDF says "Roles: Not agreed yet". The contribution statement depends on this. | Overdue (was due 17-18 Nov) |
| [ ] | **Public GitHub repository** | The progress PDF says the repo is private and "must be made public before submission". The remote is `github.com/ashar-pyramid/ge2340-roommate-matching` and it is still private (GitHub returns 404 to an anonymous request). | Before submission |
| [ ] | **Phase 2 report** | No Phase 2 report exists. `Phase1_Template.tex` is still the Phase 1 template with placeholder authors. The body text is group-written (AI-assisted coding is allowed, the report text is not). The course style file is now available privately in `doc/ge2340_project.sty` and the build command is in the README. | 22-26 Nov |
| [ ] | **Slides, video, contribution statement** | None present. Phase 2 requires a slides PDF matching the video, a 12-15 minute video with every member speaking, and a signed contribution statement totalling 100%. | 26-29 Nov |
| [x] | **Data-deletion procedure** | `roommate/delete_data.py` (dry run by default, `--yes` to delete) plus the checklist in `docs/DATA_DELETION.md`. | Done |

The **Phase 2 and contribution-statement templates** named in the template header
are not on this machine; download them from Canvas before writing the report.

## 3. Documentation and reproducibility

- [x] **README updated**: setup, Windows and Unix commands, Python 3.12 requirement, `roommate.evaluate`, `roommate.figures`, `roommate.text --download`, the demo, the tests, real-data steps and the LaTeX build command.
- [x] **`requirements.txt` pinned** to the versions the suite passes with, plus `streamlit` (demo only).
- [x] **`.gitignore` fixed**: the uncommitted `*.tex` line is gone, so the Phase 2 report source can be committed. `results/`, `figures/`, real data and the private `doc/` folder stay ignored.
- [x] **LaTeX setup partly fixed**: `doc/ge2340_project.sty` is in place privately (git-ignored) and the compile command is in the README. This machine has no TeX distribution installed, so the compile itself was not tested here.
- [ ] **The 17 Nov PDFs in `planning/` are stale**: they say B and C are "Next" and list 8 automatic checks. They are now out of date (52 tests, all methods, figures and demo). Regenerate or replace the code overview and progress update with the new TODO/README before the report.
- [ ] **Phase 2 report text** (see section 2) - the AI assistant wrote code and documentation, not the report body, per `PLAN.md` section 10.

## 4. What is not a failure yet

As of **18 Nov**, these are still on schedule and should not be marked "missing":

- Survey collection until 23 Nov (target 100, minimum 60).
- Real-data cleaning, anonymisation, freeze and full rerun on 24-25 Nov.
- Final tables and figures from real data on 24-25 Nov.
- Report and slides in the 22-26 Nov window.
- Rehearsal and video recording on 26-27 Nov.
- Final checks, signatures and Canvas upload on 28-30 Nov.

## 5. Suggested order (remaining work)

1. **By 21-22 Nov:** regenerate the code overview / progress documents from the current README, TODO and figures (the 17 Nov PDFs are stale).
2. **23-25 Nov:** close the survey, export the CSV into `data/raw/`, run `roommate.evaluate --tag real`, then `roommate.figures --tag real`; replace the fake numbers in the report and slides.
3. **22-26 Nov:** write the Phase 2 report (with the Canvas templates) and the slides.
4. **Before 30 Nov:** make the repo public (check the link in incognito), add the contribution statement, record the video, then delete the real data with `roommate/delete_data.py --yes` and record the date.

## 6. Verification snapshot (18 Nov, evening)

| Check | Result |
|---|---|
| `python -m roommate.run data/fake/fake_responses.csv --method C --single-rooms "Male=3,Female=2"` | runs, prints cleaning log, pairs, singles and per-step counts |
| `python -m roommate.evaluate data/fake/fake_responses.csv --tag fake` | writes all Phase 1 tables plus `cohort.csv`, `pairs.csv`, `clusters.csv`, `progress.csv`, `summary.json` |
| `python -m roommate.figures --tag fake` | 10 PNG + 10 PDF in `figures/fake/` |
| `python -m roommate.evaluate ... --figures` | evaluation then 20 figure files, one command |
| `python -m roommate.delete_data` | dry run lists the four data folders, deletes nothing |
| `python -m pytest` | **52 passed** |
| `python -c "import roommate.demo_app"` with streamlit absent | imports (streamlit is optional) |

The fake-data numbers above are practice only and must never be reported as findings.
