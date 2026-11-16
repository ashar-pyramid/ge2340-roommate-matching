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

The survey is anonymous. Real responses are **not** stored in this repository.

## Repository layout

| Folder | Contents |
|---|---|
| `roommate/` | Matching code (A, B, C), evaluation and demo. |
| `tests/` | Automated checks for the code. |
| `data/fake/` | Made-up practice data for testing the code. **Not real responses.** |
| `survey/` | Survey questions, change log and the Apps Script used to edit the form. |
| `planning/` | Phase 2 project plan. |
| `PLAN.md` | Plan for the code. |

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m roommate.fake --n 100                              # make practice data
.venv/bin/python -m roommate.run data/fake/fake_responses.csv --method A
.venv/bin/python -m pytest                                              # run the checks
```

For real data: in the Google Sheet linked to the form, use File → Download → CSV, save it to `data/raw/` (never committed), and pass that path instead.
