# Not Done / Gap Analysis

Status checked on **19 Nov 2026**, after the AI-extension merge and the output-layer
adaptation (figures F11-F13, demo app, evaluation tables).

Sources reviewed: the PDFs in `planning/`, `README.md`, `PLAN.md`, `survey/questions.md`, `survey/CHANGES.md`, `survey/form_fixes.gs`, all files in `roommate/` (including the new `learn.py`, `anomaly.py`, `roommate_types.py`), all files in `tests/`, and the `figures/fake/` output.

## Bottom line

The code and output layer are complete: A/B/C matching, cleaning with free-text anonymisation, scoring, text scores, the full evaluation, the three AI extensions (learned weights, unusual-response detection, roommate types), figures F1-F13, the demo app with the AI extras, per-step logs, single-room options on both commands, a data-deletion script, and **77 passing tests**. On fake data the whole pipeline runs end-to-end, including one-command figure redraw. All AI additions run by default and each has an opt-out flag (`--no-ai`, `--no-text`, `--no-learned`, `--no-anomaly`, `--no-types`) for report comparisons.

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
- [x] Text embeddings with TF-IDF fallback (`roommate/text.py`; uses a project-local model copy when present).
- [x] Evaluation: main comparison, ablations, ratings check, by-stay table, worst pairs, simulated cohorts and runtime (`roommate/evaluate.py`).
- [x] **AI extensions merged 19 Nov**: learned weights from the profile ratings with grouped cross-validation and bootstrap (`roommate/learn.py`), Isolation Forest unusual-response detection checked against the trap questions (`roommate/anomaly.py`), and K-Means "roommate types" (`roommate/roommate_types.py`). Outputs: `learned_weights.csv`, `learned_cv.csv`, `unusual.csv`, `roommate_types.csv`, row "C (learned weights)" in the main comparison.
- [x] **Figures F1-F13** from one command: `python -m roommate.figures --tag fake` writes one PNG per figure plus one combined PDF (`all_figures.pdf`) for all thirteen promised figures under `figures/fake/` (`roommate/figures.py`; `roommate.evaluate --figures` draws them after a run). F11 = learned weights, F12 = roommate types, F13 = unusual responses; F1/F4/F5 now cover the learned-weights variant and AI extensions.
- [x] **Good-pair threshold on every command line**: `--threshold` on `roommate.evaluate` (recomputes the reported shares), `roommate.run` (printed summary) and `roommate.figures` (redraws F4/F5/F7 for another cutoff, recomputing the shares from the saved `pairs.csv` / `ablation_pairs.csv`). Default stays 0.7.
- [x] **Demo app adapted** (`roommate/demo_app.py`): Streamlit app with cohort path, approach A/B/C, single rooms, threshold, pairs table, top features, A/B/C comparison, sidebar on/off switches for the four AI additions (text term, learned weights, roommate types, unusual responses; all on by default), and sections for learned weights (with CV summary), roommate types and unusual responses. Streamlit is lazily imported, so all helpers are tested without it.
- [x] **Evaluation pipeline fixed and adapted**: the AI-extension merge left `evaluate.py` with a missing `anomaly` import and an undefined `encoded` variable (it crashed at the unusual-response step); both are fixed. The learned-weights matching is now included in the figure artifacts (`pairs.csv`, by-stay and worst-pair tables), and `summary.json` records the learned-weight, unusual-response and roommate-type results.
- [x] **Single-room control in the CLI**: `--single-rooms "Male=3,Female=2"` on both `roommate.run` and `roommate.evaluate` (`roommate/matching.py` `parse_single_rooms`).
- [x] **Per-step logs**: loading, encoding, cleaning, pair scores, text scores and each matching method record counts (`roommate/progress.py`); `roommate.evaluate` saves `results/<tag>/progress.csv`, `roommate.run --log` saves it too.
- [x] **Optional AI switches**: `roommate.evaluate --no-ai` (all four AI additions off), `--no-text`, `--no-learned`, `--no-anomaly`, `--no-types`; `roommate.run --method C --no-text`. Defaults stay on; `summary.json` records which were on under `"ai"`, and F11-F13 fall back to placeholders when their tables are skipped.
- [x] **Tests**: privacy redaction, CLI options (including the new AI switches), per-step counts, extra evaluation tables, figures (F1-F13 and missing-table placeholders), demo helpers (including the AI extras) and the AI-extension tests. Full suite: **77 passed**.
- [x] Whole pipeline runs end-to-end on fake data; the real MiniLM model is active.

## 1. Code that is not done

Nothing from the previous gap list is still open.

| Status | Item | Evidence |
|---|---|---|
| [x] | Figures F1-F13 | `roommate/figures.py`; 13 PNG + one combined PDF (`all_figures.pdf`) in `figures/fake/`; `tests/test_figures.py` |
| [x] | Demo app with the AI extras | `roommate/demo_app.py`; `tests/test_demo.py` (17 cases, Streamlit not required) |
| [x] | Free-text anonymisation | `roommate/clean.py` `redact_pii` + `tests/test_privacy.py`; runs inside `clean()` before any scoring |
| [x] | Single-room control in the CLI | `--single-rooms` on `run.py` and `evaluate.py`; `tests/test_cli.py`, `tests/test_evaluate.py` |
| [x] | Per-step logs | `roommate/progress.py`, written by every step; `progress.csv` in results |
| [x] | AI extensions + their output layer | `learn.py`, `anomaly.py`, `roommate_types.py`; tables and figures F11-F13; `tests/test_ai_extras.py` |
| [x] | Optional AI switches | `--no-ai`, `--no-text`, `--no-learned`, `--no-anomaly`, `--no-types` on `evaluate`, `--no-text` on `run`; `tests/test_evaluate.py`, `tests/test_cli.py` |
| [x] | Evaluation pipeline after the merge | `anomaly` import and `encoded` variable fixed; learned matching added to the figure tables |
| [x] | Tests for the missing pieces | 77 tests, see `tests/` |

## 2. Project and data work that is not done

| Status | Missing item | Evidence | When |
|---|---|---|---|
| [ ] | **Run on real survey data** | Only `data/fake/` exists; there is no `data/raw/` yet. The pipeline is ready: `python -m roommate.evaluate data/raw/<file>.csv --tag real` then `python -m roommate.figures --tag real`. | Survey closes 23 Nov; run 24-25 Nov |
| [ ] | **Dry run on the real survey export** | Export the current responses from the Google Sheet (File → Download → CSV) into `data/raw/` and run `roommate.evaluate` once, to catch any column-name or answer-format surprise before the survey closes. Do not look at the profile-rating results yet; this is only a format check. | As soon as possible (before 23 Nov) |
| [ ] | **Public GitHub repository** | The progress PDF says the repo is private and "must be made public before submission". The remote is `github.com/ashar-pyramid/ge2340-roommate-matching` and it is still private (GitHub returns 404 to an anonymous request). | Before submission |
| [ ] | **Phase 2 report** | No Phase 2 report exists. `Phase1_Template.tex` is still the Phase 1 template with placeholder authors. The body text is group-written (AI-assisted coding is allowed, the report text is not). The course style file is in `doc/ge2340_project.sty` and the build command is in the README. | 22-26 Nov |
| [ ] | **Slides, video, contribution statement** | None present. Phase 2 requires a slides PDF matching the video, a 12-15 minute video with every member speaking, and a signed contribution statement totalling 100%. | 26-29 Nov |
| [x] | **Data-deletion procedure** | `roommate/delete_data.py` (dry run by default, `--yes` to delete) plus the checklist in `docs/DATA_DELETION.md`. | Done |

The **Phase 2 and contribution-statement templates** named in the template header
are not on this machine; download them from Canvas before writing the report.

## 3. Documentation and reproducibility

- [x] **README rebuilt**: setup, Windows and Unix commands, Python 3.12 requirement, `roommate.evaluate`, `roommate.figures`, `roommate.text --download`, the demo, the tests, real-data steps, "What the AI does", the F1-F13 figure list, a full **Command line reference** (every command and flag, including the tags and the optional AI switches), the full-run and test-every-flag one-liners. (The AI-extension merge had left the Setup section with stray duplicated macOS commands and the "What the AI does" section inside a code block; that is repaired.)
- [x] **`requirements.txt` pinned** to the versions the suite passes with, plus `streamlit` (demo only). No new packages were needed for the AI extensions.
- [x] **`.gitignore` fixed**: the uncommitted `*.tex` line is gone, so the Phase 2 report source can be committed. `results/`, `figures/`, `models/`, real data and the private `doc/` folder stay ignored.
- [x] **LaTeX setup partly fixed**: `doc/ge2340_project.sty` is in place privately (git-ignored) and the compile command is in the README. This machine has no TeX distribution installed, so the compile itself was not tested here.
- [ ] **Planning PDFs partly stale**: the **Code Overview** PDF was regenerated on 19 Nov (AI-technique table, 27 tests) but predates the figure/demo/flags adaptation (now 77 tests, F1-F13, optional AI switches), so it needs one final regeneration before the report. The **17 Nov Progress Update** is stale (says B and C are "Next", 8 tests). Regenerate or replace both from the current README/TODO/figures.
- [ ] **Phase 2 report text** (see section 2) - the AI assistant wrote code and documentation, not the report body, per `PLAN.md` section 10.

## 4. What is not a failure yet

As of **19 Nov**, these are still on schedule and should not be marked "missing":

- Survey collection until 23 Nov (target 100, minimum 60).
- Real-data cleaning, anonymisation, freeze and full rerun on 24-25 Nov.
- Final tables and figures from real data on 24-25 Nov.
- Report and slides in the 22-26 Nov window.
- Rehearsal and video recording on 26-27 Nov.
- Final checks, signatures and Canvas upload on 28-30 Nov.

## 5. Suggested order (remaining work)

1. **By 21-22 Nov:** regenerate the code overview / progress documents from the current README, TODO and figures (both PDFs are older than the code).
2. **23-25 Nov:** close the survey, export the CSV into `data/raw/`, run `roommate.evaluate --tag real`, then `roommate.figures --tag real`; replace the fake numbers in the report and slides.
3. **22-26 Nov:** write the Phase 2 report (with the Canvas templates) and the slides.
4. **Before 30 Nov:** make the repo public (check the link in incognito), add the contribution statement, record the video, then delete the real data with `roommate/delete_data.py --yes` and record the date.

## 6. Verification snapshot (19 Nov)

| Check | Result |
|---|---|
| `python -m roommate.run data/fake/fake_responses.csv --method C --single-rooms "Male=3,Female=2"` | runs, prints cleaning log, pairs, singles and per-step counts |
| `python -m roommate.evaluate data/fake/fake_responses.csv --tag fake` | writes all Phase 1 tables plus `cohort.csv`, `pairs.csv`, `clusters.csv`, `progress.csv`, `summary.json`, and the AI tables `learned_weights.csv`, `learned_cv.csv`, `unusual.csv`, `roommate_types.csv` |
| `python -m roommate.evaluate ... --no-ai` | baseline run: 12 tables (no AI tables), `"ai"` flags all false in `summary.json`, 2 ablation rows |
| `python -m roommate.evaluate ... --no-text` | C questionnaire-only (`text_method: "off"`), learned/anomaly/types still run |
| `python -m roommate.run ... --method C --no-text` | prints `Text term: off`, no embedding model load |
| `python -m roommate.evaluate ... --threshold 0.8` | reported `share_good` computed at 0.8 |
| `python -m roommate.figures --tag fake` | 13 PNG + 1 combined PDF (14 files) in `figures/fake/` |
| `python -m roommate.figures --tag fake --threshold 0.8` | 14 figure files with the 0.8 good-pair line; F4/F5/F7 shares recomputed from the saved pair scores |
| `python -m roommate.evaluate ... --figures` | evaluation then 14 figure files, one command |
| `python -m roommate.delete_data` | dry run lists the four data folders, deletes nothing |
| `python -m pytest` | **77 passed** |
| `python scripts/check_all_flags.py` | **30 checks passed, 0 failed** (every CLI flag, AI switches, threshold, figures, delete-data, text help, pytest) |
| `python -c "import roommate.demo_app"` with streamlit absent | imports (streamlit is optional) |

The fake-data numbers above are practice only and must never be reported as findings.

## 5. Review on 20 Nov (charts and demo)

- All 13 charts checked against the saved result tables: the numbers match.
- Fixed F12: colours compared the types only with each other, so with 2 types every cell was fully red or blue and a 0.3-point difference looked as strong as a 2-point one. Colours now show each type's difference from the average student in answer points.
- Fixed F2: the "Free text anonymised" step is no longer drawn as a removal reason (it removes nobody).
- Fixed the ablation table: `total_weight_w` was measured with a different objective on each row, so the totals could not be compared (C without text appeared to beat C full). Every row now uses the same objective as the main table.
- Demo app checked headlessly (Streamlit AppTest): runs and shows every section with no errors. Replaced the retiring `use_container_width` setting with `width="stretch"` so a newer Streamlit cannot break the demo before recording; `requirements.txt` now asks for `streamlit>=1.50`.
- Decisions settled: equal weights and good-pair threshold 0.7 (both already the defaults).
