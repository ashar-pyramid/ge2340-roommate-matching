# Roommate Matching for Student Residence

GE2340 (CityU, 2026/27 Semester A) course project, Group 25.

We match students in a student residence into roommate pairs (or single rooms) using a lifestyle survey and an optional free-text self-description. We compare three approaches:

- **A. Rule-based scoring (baseline):** a weighted pair score, then greedy pairing.
- **B. Clustering then pairing:** K-Means on lifestyle answers, then greedy pairing within each cluster.
- **C. Maximum-weight graph matching (main method):** Edmonds' blossom algorithm on a graph whose edge weights combine the questionnaire score, a text-similarity score and intended length of stay.

## Survey

- Live form: https://docs.google.com/forms/d/e/1FAIpQLSf5iyoJzawxI1j8doE56BMuLipnQLq_dSV4_nOH66Knj9lWpQ/viewform
- Questions and how each answer is turned into numbers: [survey/questions.md](survey/questions.md)
- Changes made to the form after review: [survey/CHANGES.md](survey/CHANGES.md)

The survey is anonymous. Real responses are **not** stored in this repository. Names, IDs and contact details are stripped from the free text before it is used (see "Privacy" below).

## Repository layout

| Folder / file | Contents |
|---|---|
| `roommate/` | Matching code (A, B, C), cleaning, scoring, evaluation, figures, demo. |
| `tests/` | Automated checks for the code. |
| `data/fake/` | Made-up practice data for testing the code. **Not real responses.** |
| `survey/` | Survey questions, change log and the Apps Script used to edit the form. |
| `planning/` | Phase 2 project plan and progress documents. |
| `figures/` | Figures F1-F10, regenerated from the results (not committed). |
| `results/` | Evaluation tables, written by `roommate.evaluate` (not committed). |
| `docs/` | Data-deletion checklist. |
| `PLAN.md` | Plan for the code. |
| `TODO.md` | What is done and what is still missing. |

## Setup

**Python 3.12 is required on this machine.** Python 3.15 does not have compatible wheels for this stack (scikit-learn, torch, sentence-transformers). The pinned versions in `requirements.txt` are the ones the test suite passes with.

Windows (PowerShell), from the repository folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m roommate.text --download   # once: fetch the text model
```

macOS / Linux:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m roommate.text --download                           # once: fetch the local text model (~90 MB)
.venv/bin/python -m roommate.fake --n 100                              # make practice data
.venv/bin/python -m roommate.run data/fake/fake_responses.csv --method C   # pairs from one method (A, B or C)
.venv/bin/python -m roommate.evaluate data/fake/fake_responses.csv --tag fake   # every measurement, saved to results/fake/
.venv/bin/python -m pytest                                              # run the checks
```

## What the AI does

- **A (baseline):** a hand-made compatibility score, then greedy pairing.
- **B:** unsupervised learning (K-Means) groups similar students, then pairs inside groups.
- **C (main):** language understanding (a local neural text model compares self-descriptions by meaning) plus search and optimisation (Edmonds' algorithm finds the best overall pairing), weighted by intended length of stay.
- **Extensions:** supervised learning of which habits matter most, from students' own ratings (tested on held-out respondents); unusual-response detection with an Isolation Forest; "roommate types" found by K-Means.

For real data: in the Google Sheet linked to the form, use File → Download → CSV, save it to `data/raw/` (never committed), and pass that path instead.
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m roommate.text --download
```

The model download is a separate, one-time step on purpose: a pipeline run never
downloads anything, so a slow or blocked network cannot make it hang. If the
model is missing, `roommate/text.py` falls back to TF-IDF and says so.

## How to run

All commands below are shown for Windows; on macOS/Linux use `.venv/bin/python`.
The examples use the made-up practice data: its numbers only show that the code
works and must never be reported as findings.

```powershell
# 1. Make practice data in the live form's column format
.venv\Scripts\python.exe -m roommate.fake --n 100

# 2. Match one cohort with one approach (--single-rooms sets single rooms per gender)
.venv\Scripts\python.exe -m roommate.run data/fake/fake_responses.csv --method C --single-rooms "Male=3,Female=2"

# 3. Full evaluation: main comparison, ablations, ratings check, by-stay, worst pairs, speed
.venv\Scripts\python.exe -m roommate.evaluate data/fake/fake_responses.csv --tag fake

# 4. Figures F1-F10 from the saved results (PNG for slides, PDF for the report)
.venv\Scripts\python.exe -m roommate.figures --tag fake
#    or: add --figures to the evaluate command above

# 5. Demo app (needs streamlit: pip install -r requirements.txt)
.venv\Scripts\streamlit.exe run roommate\demo_app.py

# 6. Tests
.venv\Scripts\python.exe -m pytest
```

## Real survey data

1. In the Google Sheet linked to the form, use **File → Download → CSV**.
2. Save it to `data/raw/` (git-ignored, never committed).
3. Run `.venv\Scripts\python.exe -m roommate.evaluate data/raw/<file>.csv --tag real`.
4. Redraw the figures with `--tag real`, then use those in the report and slides.

The cleaning step anonymises the free text automatically: names, emails, links,
phone numbers, student IDs and social handles become `[name]`, `[email]`,
`[link]`, `[phone]`, `[id]` and `[handle]`. The redaction cannot catch every
possible name, so the group still reads the real free text once before analysis.

After the course, delete the real data with `python -m roommate.delete_data --yes`
(see [docs/DATA_DELETION.md](docs/DATA_DELETION.md)).

## Figures

`roommate/figures.py` draws all ten figures promised in [PLAN.md](PLAN.md): F1
workflow, F2 who answered, F3 answer spread, F4 main comparison, F5 pair-score
distribution, F6 ratings check, F7 ablations, F8 runtime, F9 matching network and
F10 K-Means clusters. It reads only `results/<tag>/`, so one command redraws
everything after the real data arrives. Each figure is saved as PNG (slides) and
PDF (report) under `figures/<tag>/`; the `fake` figures are practice only.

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
  three approaches, the evaluation, the figures, the demo and a larger test suite.
