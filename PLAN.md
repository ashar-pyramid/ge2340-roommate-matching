# Code plan

Goal: implement the three approaches promised in Phase 1 (A, B, C), run the promised evaluation, and have a demo for the video. Build and test everything on **fake data first**, then rerun on the real survey data once collection closes (~23 Nov).

Language and tools: Python 3, pandas, numpy, scikit-learn (K-Means), networkx (`max_weight_matching`), scipy (Spearman), sentence-transformers (small local model, e.g. `all-MiniLM-L6-v2`), matplotlib (figures), Streamlit (demo).

## 1. Pipeline

```
Google Sheet export (CSV, kept out of git)
  -> load + encode answers as numbers          roommate/load.py
  -> clean (attention, consistency, duplicates) roommate/clean.py
  -> pair scores c_ij, text scores t_ij         roommate/scoring.py, roommate/text.py
  -> matching: A / B / C                        roommate/approach_a.py, approach_b.py, approach_c.py
  -> evaluation, ablations, figures             roommate/evaluate.py
  -> demo app                                   roommate/demo_app.py
```

Each step writes its counts (rows in, rows out, reason) to a log, so the report can state exact numbers.

## 2. Data

- **Real data:** CSV export of the linked Google Sheet, saved to `data/raw/` (git-ignored). Encoding of every answer: see `survey/questions.md`.
- **Fake data:** `roommate/fake.py` generates N made-up respondents with the same columns, saved to `data/fake/`. Used only for building and testing. Never reported as results.
- **Simulated cohort (for scale):** resample rows of the cleaned real data per gender to N = 300 and 1,000, then randomly shift each answer by ±1 with a small probability so the copies are not identical. The simulated cohort has no free text, so C runs questionnaire-only on it. Shift probability: 0.2 (fixed).

## 3. Pair score c_ij (Approach A, and part of C)

For each feature k (bedtime, waketime, tidiness, cleaning, silence, study_groups, guests, noise_ok, temperature):

    sim_k(i, j) = 1 - |x_ik - x_jk| / (max_k - min_k)        (in [0, 1])
    c_ij        = sum_k w_k * sim_k(i, j)  with sum_k w_k = 1  (in [0, 1])

- **Weights w_k are fixed and committed to the repo before anyone looks at the profile ratings**, so the Spearman check stays independent. **Decided (20 Nov): equal weights** — all 9 questions count 1/9. This is the default in `roommate/scoring.py`.
- "Top contributing features" for a pair = the features with the highest and lowest w_k · sim_k, shown next to each pair.

## 4. Approaches

**A. Greedy baseline.** Within each gender, sort all pairs by c_ij and take the best pair whose two students are both still free, until everyone is placed. Leftover odd student → single room.

**B. K-Means then pairing.** Standardise the 9 features, run K-Means (k chosen by silhouette score, k = 2…6), then run greedy pairing (as in A) inside each cluster. Students left over in odd-sized clusters are paired greedily across clusters. We report how many students were leftovers.

**C. Maximum-weight matching (main method).**

    w_ij = (c_ij + t_ij) * (s_i + s_j) / 2

- t_ij: cosine similarity of the two students' text embeddings, rescaled to the range of c_ij. If either student wrote no text, t_ij = c_ij.
- s_i: intended stay (one semester = 1/3, one year = 2/3, longer = 1).
- Run `networkx.max_weight_matching(G, maxcardinality=True)` separately for each gender.
- Single rooms: add one dummy node per single room, joined to every student with weight 0. A student matched to a dummy gets the single room.

**AI elements in C (say this clearly in the report and video):** C is not "AI only for the text". It combines (1) language understanding: a local neural sentence-embedding model compares self-descriptions by meaning; (2) search and optimisation: Edmonds' algorithm searches an enormous space of possible pairings for the best one; (3) learning: the pair-score weights can be learned from students' own ratings (4b). B adds unsupervised learning (K-Means).

## 4b. AI extensions (added 19 Nov, after a group discussion)

These extend Phase 1; nothing promised in Phase 1 is dropped. The original C with fixed equal weights stays the pre-registered main method.

1. **Learned weights** (`roommate/learn.py`, supervised learning). For every rating a respondent gave a profile, we know the 9 per-question similarities. Fit `rating ≈ a + Σ b_k · sim_k` with non-negative least squares; learned weights `w_k = b_k / Σ b_k` show which habits matter most to students. Judged fairly: 5-fold cross-validation split by respondent, repeated 5 times, comparing learned vs equal weights on the *same held-out people*. Bootstrap over respondents (300 refits) gives a 90% range for each weight. Then run "C (learned weights)" and compare it with C. With ~100 respondents the weights will be rough; if learned C is not better, we report that.
2. **Unusual-response detection** (`roommate/anomaly.py`, unsupervised). An Isolation Forest (expected share of unusual responses fixed at 5%) runs on all consented responses before the trap questions are applied, so we can report how well it agrees with the traps. Flags never remove anyone from the main results (cleaning rules were fixed in advance); one extra comparison shows C with flagged responses also removed.
3. **Roommate types** (`roommate/roommate_types.py`, unsupervised). K-Means on all paired-eligible respondents; each cluster is named by the answers where it differs most from the average student (e.g. "early riser, early bedtime, dislikes noise"). A descriptive finding for the slides.

## 5. Evaluation (what Phase 1 promised)

| Measure | Where |
|---|---|
| Mean pair score c_ij, lowest pair score, share of pairs above threshold τ — for A, B, C | Main results table |
| Total weight Σ w_ij for A, B, C | Main results table |
| Spearman correlation between each respondent's 1–5 profile ratings and c(respondent, profile) | Validity check |
| Ablation: C without text (t_ij = c_ij for everyone) | Ablation table |
| Ablation: C without stay weighting (s_i = 1 for everyone) | Ablation table |
| Results broken down by intended stay | Table or figure |
| Runtime for 100, 300, 1,000 students | Scale figure |
| Worst pairs and failure cases | Discussion |
| Learned weights with 90% ranges; held-out agreement learned vs equal; C (learned weights) row | Results (extension) |
| Isolation Forest flags vs trap questions; C with flagged responses removed | Data / Discussion |
| Roommate types (cluster sizes and descriptions) | Results or slides |

- **Threshold τ = 0.7 (decided 20 Nov)**, fixed before running on real data. It is the default on every command (`--threshold` can change it for a sensitivity check).
- **Profiles A–E encoded with the same scales** (as in `roommate/schema.py`):

| Profile | bedtime | waketime | tidiness | cleaning | silence | study_groups | guests | noise_ok | temperature |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 1 | 5 | 5 | 5 | 1 | 2 | 1 | 1 |
| B | 5 | 5 | 1 | 1 | 1 | 3 | 4 | 5 | 2 |
| C | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 3 | 2 |
| D | 2 | 2 | 2 | 2 | 1 | 4 | 4 | 4 | 3 |
| E | 4 | 4 | 5 | 5 | 5 | 1 | 2 | 1 | 1 |

- Negative results are reported honestly (e.g. if the correlation is weak or C barely beats A).

## 6. Figures (report and slides)

`roommate/figures.py` draws every figure from the saved results, so one command redraws them all when the real data arrives. All figures use one consistent style and are saved to `figures/` as PNG (slides) and PDF (report).

| # | Figure | Shows | Use |
|---|---|---|---|
| F1 | Workflow diagram | Survey → cleaning → scoring → A/B/C → evaluation | Report §3, slides |
| F2 | Who answered | Responses kept vs removed (and why); answers per stay length and gender | Report §2, slides |
| F3 | Lifestyle answer spread | How students answered each of the 9 lifestyle questions | Slides |
| F4 | Main comparison | Mean pair score, lowest pair score and share of good pairs for A, B, C | Report §4, slides |
| F5 | Pair score distribution | Spread of pair scores for A, B, C (box or strip plot) | Report §4, slides |
| F6 | Ratings vs our score | Profile ratings (1–5) against c_ij, with Spearman ρ | Report §4, slides |
| F7 | Ablations | C vs C without text vs C without stay weighting | Report §4 or slides |
| F8 | Speed | Runtime of A, B, C for 100, 300 and 1,000 students | Slides |
| F9 | Matching picture | A small group of students drawn as a network, with C's chosen pairs highlighted | Slides, demo |
| F10 | Clusters | Approach B's K-Means groups drawn in 2-D | Slides |
| F11 | What matters to students | Learned weight per question with its 90% range, next to the equal weight | Report §4, slides |
| F12 | Roommate types | The K-Means types with their size and description | Slides |
| F13 | Unusual responses | Isolation Forest score per response, trap failures highlighted | Slides or Discussion |

The report has room for about 3 figures plus 1–2 tables (4–6 pages); the slides can use most of them.

## 7. Demo (for the video)

A small Streamlit app: load a cohort CSV (fake or anonymised real), choose approach A/B/C and number of single rooms, then show the pairs, their scores and top contributing features, plus a summary bar chart comparing A, B and C.

## 8. Milestones

| By | Done |
|---|---|
| 17 Nov ✅ | Fake data generator, loading/encoding, cleaning, c_ij, Approach A; Approaches B and C, text term, evaluation end-to-end on fake data |
| 19 Nov ✅ | AI extensions: learned weights, unusual-response detection, roommate types |
| 19 Nov ✅ | Figures F1–F13, demo app, privacy redaction, data deletion, per-step logs, AI on/off switches (SI Yik Him, PRs #1–#2) |
| 20 Nov ✅ | Charts checked against the result tables (F12 colour scale and F2 fixed; ablation total weight made comparable); demo checked; equal weights and τ = 0.7 confirmed as defaults |
| 24 Nov | Survey closed; rerun everything on real data; final tables and figures |
| 25 Nov | Code frozen; README updated with how to run |

## 9. Decisions (settled 20 Nov)

- Weights w_k: equal (1/9 each).
- Threshold τ: 0.7.
- Shift probability for the simulated cohort: 0.2.

## 10. Rules we follow

- No real responses in the repo; no invented survey data — if we get fewer than 100 responses, we report the real number.
- AI-assisted coding is allowed by the course; report text is written by the group.
