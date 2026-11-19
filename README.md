# Roommate Matching for Student Residence

GE2340 (CityU, 2026/27 Semester A) course project, Group 25.

We match students in a student residence into roommate pairs (or single rooms) using a lifestyle survey and an optional free-text self-description. We compare three approaches:

- **A. Rule-based scoring (baseline):** a weighted pair score, then greedy pairing.
- **B. Clustering then pairing:** K-Means on lifestyle answers, then greedy pairing within each cluster.
- **C. Maximum-weight graph matching (main method):** Edmonds' blossom algorithm on a graph whose edge weights combine the questionnaire score, a text-similarity score and intended length of stay.

## What the AI does

- **A (baseline):** a hand-made compatibility score, then greedy pairing.
- **B:** unsupervised learning (K-Means) groups similar students, then pairs inside groups.
- **C (main):** language understanding (a local neural text model compares self-descriptions by meaning) plus search and optimisation (Edmonds' algorithm finds the best overall pairing), weighted by intended length of stay.
- **Extensions:** supervised learning of which habits matter most, from students' own ratings (tested on held-out respondents); unusual-response detection with an Isolation Forest; "roommate types" found by K-Means. All three run inside `roommate.evaluate` and are drawn as figures F11-F13.

## Survey

- Live form: https://docs.google.com/forms/d/e/1FAIpQLSf5iyoJzawxI1j8doE56BMuLipnQLq_dSV4_nOH66Knj9lWpQ/viewform
- Questions and how each answer is turned into numbers: [survey/questions.md](survey/questions.md)
- Changes made to the form after review: [survey/CHANGES.md](survey/CHANGES.md)

The survey is anonymous. Real responses are **not** stored in this repository. Names, IDs and contact details are stripped from the free text before it is used (see "Privacy" below).

## Repository layout

| Folder / file | Contents |
|---|---|
| `roommate/` | Matching code (A, B, C), cleaning, scoring, AI extensions, evaluation, figures, demo. |
| `tests/` | Automated checks for the code. |
| `data/fake/` | Made-up practice data for testing the code. **Not real responses.** |
| `survey/` | Survey questions, change log and the Apps Script used to edit the form. |
| `planning/` | Phase 2 project plan and progress documents. |
| `scripts/` | Checks (every command line flag in one run). |
| `figures/` | Figures F1-F13, regenerated from the results (not committed). |
| `results/` | Evaluation tables, written by `roommate.evaluate` (not committed). |
| `docs/` | Data-deletion checklist. |
| `PLAN.md` | Plan for the code. |
| `TODO.md` | What is done and what is still missing. |

## Setup

**Use Python 3.12–3.14.** Tested with Python 3.12 on Windows and 3.14 on macOS; Python 3.15 does not have compatible wheels for this stack yet (scikit-learn, torch, sentence-transformers). The pinned versions in `requirements.txt` are the ones the test suite passes with.

Windows (PowerShell), from the repository folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m roommate.text --download   # once: fetch the text model
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m roommate.text --download
```

The model download is a separate, one-time step on purpose: a pipeline run never
downloads anything, so a slow or blocked network cannot make it hang. If the
model is missing, `roommate/text.py` falls back to TF-IDF and says so.

For real data: in the Google Sheet linked to the form, use File → Download → CSV,
save it to `data/raw/` (never committed), and pass that path instead.

## How to run

All commands below are shown for Windows; on macOS/Linux use `.venv/bin/python`.
The examples use the made-up practice data: its numbers only show that the code
works and must never be reported as findings.

```powershell
# 1. Make practice data in the live form's column format
.venv\Scripts\python.exe -m roommate.fake --n 100

# 2. Match one cohort with one approach (--single-rooms sets single rooms per gender)
.venv\Scripts\python.exe -m roommate.run data/fake/fake_responses.csv --method C --single-rooms "Male=3,Female=2"

# 3. Full evaluation: main comparison, learned weights, unusual responses,
#    roommate types, ablations, ratings check, by-stay, worst pairs, speed
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag fake

# 4. Figures F1-F13 from the saved results (13 PNGs for slides + one combined PDF)
.venv\Scripts\python.exe -m roommate.figures --tag fake
#    or: add --figures to the evaluate command above

# 5. Demo app (needs streamlit; the sidebar has on/off switches for the AI additions)
.venv\Scripts\streamlit.exe run roommate\demo_app.py

# 6. Tests
.venv\Scripts\python.exe -m pytest
```

### Full run (one command)

For a complete end-to-end test (practice data -> whole evaluation with the AI
additions -> figures F1-F13 -> test suite), copy-paste one of these from the
repository root.

Windows (PowerShell, one line):

```powershell
.venv\Scripts\python.exe -m roommate.fake --n 100; .venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag fake --figures; .venv\Scripts\python.exe -m pytest
```

macOS / Linux (one line):

```bash
.venv/bin/python -m roommate.fake --n 100 && .venv/bin/python -m roommate.evaluate data/fake/fake_responses.csv --tag fake --figures && .venv/bin/python -m pytest
```

Expected result: `results/fake/` with 17 tables, `figures/fake/` with 13 PNG
files plus one combined PDF (`all_figures.pdf`), and `77 passed` from pytest. This
takes about 2 minutes; almost all of it is the 1,000-student speed test. For a
quick smoke test, skip that with `--sizes 100,300` on the evaluate command (about
half a minute in total):

```powershell
.venv\Scripts\python.exe -m roommate.fake --n 100; .venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag fake --sizes 100,300 --figures; .venv\Scripts\python.exe -m pytest
```

The individual steps are the commands in the block above if a step fails and you
want to rerun only that part. The demo app is not part of this run because it
needs a browser; start it with `streamlit run roommate\demo_app.py` when needed.
Every command and every flag is listed in the **Command line reference** below.

### Test every flag (one copy-paste)

This one command runs **every command line flag** on practice data in a temporary
folder, checks the result of each, and prints a PASS/FAIL line per check. The
repository is not modified, and the temporary files are removed afterwards.

Windows (PowerShell):

```powershell
.venv\Scripts\python.exe scripts\check_all_flags.py
```

macOS / Linux:

```bash
.venv/bin/python scripts/check_all_flags.py
```

It covers `roommate.fake` (`--n/--seed/--out`), `roommate.run`
(`--method/--threshold/--show/--single-rooms/--no-text/--log`),
`roommate.evaluate` (`--tag/--sizes/--threshold/--single-rooms/--figures`,
`--no-ai`, `--no-text`, `--no-learned`, `--no-anomaly`, `--no-types`),
`roommate.figures` (`--tag/--results/--out/--threshold`),
`roommate.delete_data` (`--root` dry run and `--yes`), `roommate.text --help`,
and finally the pytest suite. Expected end of the output:

```
30 passed, 0 failed
```

It takes about a minute or two. The pytest step needs the practice results in
`results/fake/` (run the "Full run" once above; if they are missing the script
skips pytest with a note). `--download` for the text model is only checked in
`--help`, because downloading needs the network.

## Command line reference

All commands are run from the repository root. Windows is shown; on macOS/Linux
use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

### Tags (the `--tag` option)

`--tag NAME` is the label of a run. `roommate.evaluate` writes its tables to
`results/<tag>/`, and `roommate.figures` writes the PNG files and the combined PDF
to `figures/<tag>/`. The default tag is `fake`. Different tags let runs sit side by
side and be compared, for example:

```powershell
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag baseline --no-ai
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag nolearn --no-learned
# compare results/baseline/ with results/nolearn/ (main_comparison.csv, ablations.csv, summary.json)
```

A tag can be any folder name. Suggested tags: `fake` (practice data), `real`
(real survey data), `baseline` (no AI additions), `nolearn`, `strict` (higher
threshold). `results/` and `figures/` are git-ignored: they can contain per-student
output, and the real ones are deleted after the course. Each run records its tag,
threshold and AI switches in `results/<tag>/summary.json`.

### `roommate.fake` — make practice data

| Option | Default | Meaning |
|---|---|---|
| `--n N` | `100` | number of made-up respondents |
| `--seed S` | `0` | random seed (the same seed gives the same file) |
| `--out PATH` | `data/fake/fake_responses.csv` | where to save the CSV |

### `roommate.run` — match one cohort with one approach

| Option | Default | Meaning |
|---|---|---|
| positional `CSV` | required | survey export (practice or real data) |
| `--method {A,B,C}` | `A` | pairing approach |
| `--threshold T` | `0.7` | good-pair threshold used in the printed summary |
| `--show N` | `10` | how many pairs to print (best and worst) |
| `--single-rooms "Male=3,Female=2"` | none | single rooms per gender (`m`/`f` accepted) |
| `--no-text` | text on | run C without the free-text term |
| `--log PATH` | none | save the per-step counts to a CSV |

### `roommate.evaluate` — full evaluation, writes `results/<tag>/`

| Option | Default | Meaning |
|---|---|---|
| positional `CSV` | required | survey export |
| `--tag NAME` | `fake` | output folder name (see Tags) |
| `--threshold T` | `0.7` | good-pair threshold; recomputes `share_good` in the tables |
| `--sizes "100,300,1000"` | all three | simulated cohort sizes for the runtime test |
| `--single-rooms "Male=3,Female=2"` | none | single rooms per gender |
| `--figures` | off | also draw figures F1-F13 after the run |
| `--no-ai` | AI on | turn off all four AI additions below (baseline run) |
| `--no-text` | text on | C uses the questionnaire score only; the ablation table drops the text rows |
| `--no-learned` | learned on | skip the learned weights and the `C (learned weights)` row |
| `--no-anomaly` | anomaly on | skip the Isolation Forest section and `unusual.csv` |
| `--no-types` | types on | skip the K-Means roommate-types table |

The four AI additions (text term in C, learned weights, unusual responses,
roommate types) are on by default; every run prints which are on and records them
under `"ai"` in `results/<tag>/summary.json`. Examples:

```powershell
# baseline only, no AI additions
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag baseline --no-ai
# default run without the learned weights
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag nolearn --no-learned
```

### `roommate.figures` — redraw F1-F13 from saved results

| Option | Default | Meaning |
|---|---|---|
| `--tag NAME` | `fake` | read `results/<tag>/`, write `figures/<tag>/` |
| `--results DIR` | `results/<tag>` | results folder to read |
| `--out DIR` | `figures/<tag>` | output folder |
| `--threshold T` | value in `summary.json` | good-pair line; F4/F5/F7 recompute `share_good` from the saved pair scores |

### `roommate.text` — text model helper

| Option | Default | Meaning |
|---|---|---|
| `--download` | off | fetch the local MiniLM text model once (needs internet, about 90 MB). After that the pipeline runs offline; if the model is missing it falls back to TF-IDF and says so. |

### `roommate.delete_data` — delete real data after the course

| Option | Default | Meaning |
|---|---|---|
| `--yes` | off (dry run) | actually delete `data/raw/`, `data/clean/`, `results/real/` and `figures/real/` |
| `--root DIR` | `.` | project folder (used by the flag-check script) |

### Demo app and tests

- Demo app: `.venv\Scripts\streamlit.exe run roommate\demo_app.py`. It is a
  Streamlit page, not a command with flags: the sidebar has the cohort CSV path,
  approach A/B/C, single rooms, the threshold slider, and on/off switches for the
  four AI additions.
- Tests: `.venv\Scripts\python.exe -m pytest`.
- Every CLI flag at once: `.venv\Scripts\python.exe scripts\check_all_flags.py`.

## Real survey data

1. In the Google Sheet linked to the form, use **File → Download → CSV**.
2. Save it to `data/raw/` (git-ignored, never committed).
3. Run `.venv\Scripts\python.exe -m roommate.evaluate data/raw/<file>.csv --tag real`.
4. Redraw the figures with `.venv\Scripts\python.exe -m roommate.figures --tag real`,
   then use those in the report and slides.

The cleaning step anonymises the free text automatically: names, emails, links,
phone numbers, student IDs and social handles become `[name]`, `[email]`,
`[link]`, `[phone]`, `[id]` and `[handle]`. The redaction cannot catch every
possible name, so the group still reads the real free text once before analysis.

After the course, delete the real data with `python -m roommate.delete_data --yes`
(see [docs/DATA_DELETION.md](docs/DATA_DELETION.md)).

## Figures

`roommate/figures.py` draws all thirteen figures promised in [PLAN.md](PLAN.md).
It reads only `results/<tag>/`, so one command redraws everything after the real
data arrives. Each figure is saved as a PNG (slides) under `figures/<tag>/`, and
all thirteen are combined into one PDF (report) at
`figures/<tag>/all_figures.pdf`; the `fake` figures are practice only.

| # | Figure | Shows |
|---|---|---|
| F1 | Workflow | Survey → cleaning → scoring → A/B/C → evaluation → tables and figures, plus the AI extensions |
| F2 | Who answered | Responses kept vs removed (and why); answers per stay length and gender |
| F3 | Lifestyle answer spread | How students answered each of the 9 lifestyle questions |
| F4 | Main comparison | Mean/lowest pair score and share of good pairs for A, B, C and C with learned weights |
| F5 | Pair score distribution | Spread of pair scores for A, B, C and C with learned weights |
| F6 | Ratings vs our score | Profile ratings (1-5) against c_ij, with Spearman ρ |
| F7 | Ablations | C vs C without text vs C without stay weighting |
| F8 | Speed | Runtime of A, B, C for 100, 300 and 1,000 students |
| F9 | Matching picture | A small group of students as a network, with C's chosen pairs highlighted |
| F10 | Clusters | Approach B's K-Means groups drawn in 2-D |
| F11 | What matters to students | Learned weight per question with its 90% bootstrap range, next to the equal weight |
| F12 | Roommate types | The K-Means types with their size and description |
| F13 | Unusual responses | Isolation Forest score per response, trap failures highlighted |

The learned weights, unusual-response flags and roommate types come from
`roommate.evaluate` (`learned_weights.csv`, `learned_cv.csv`, `unusual.csv`,
`roommate_types.csv`); F11-F13 draw placeholders if those tables are missing.

`--threshold` redraws the figures for a different good-pair cutoff without
rerunning the evaluation: the line and labels use the new value, and F4/F5/F7
recompute `share_good` from the saved pair scores so the bars and the line agree.
Without the flag each figure uses the threshold stored in `results/<tag>/summary.json`.

## Report (LaTeX)

The course style file `ge2340_project.sty` is a private course file, so it lives in
`doc/` (git-ignored, never committed), together with the current
`Phase1_Template.tex`. Put `doc/` on TeX's search path and compile the template
from there:

```powershell
$env:TEXINPUTS = "doc;"   # Windows; on macOS/Linux: export TEXINPUTS="doc:"
pdflatex doc/Phase1_Template.tex
```

If the group wants the report source in the public repository, keep the Phase 2
`.tex` file at the repository root: `doc/` is private and ignored, the root is not.

This machine has no TeX distribution installed at the moment, so the compile has
not been tested here. The Phase 2 and contribution-statement templates named in
the template header are not in this repository yet; they must be downloaded from
Canvas before the Phase 2 report.

## Privacy

- Real responses live only in `data/raw/`, `data/clean/`, `results/real/` and
  `figures/real/`, all git-ignored, and are deleted after the course.
- Free text is anonymised in `roommate/clean.py` (`redact_pii`) before scoring.
- No invented survey data is ever reported; if the survey gets fewer than 100
  responses, we report the real number.

## Notes for the group

- `TODO.md` is the running gap analysis: what is done and what is still open.
- The two 17 Nov PDFs in `planning/` describe a slightly older state of the code
  (they still list B and C as "next" and show 8 tests); the code now has all
  three approaches, the AI extensions, the evaluation, the figures, the demo and
  a larger test suite.
