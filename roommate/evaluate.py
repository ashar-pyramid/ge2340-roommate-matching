"""Run every measurement promised in Phase 1 and save the tables.

Usage:  python -m roommate.evaluate data/fake/fake_responses.csv --tag fake

Writes CSV/JSON tables to results/<tag>/ and prints a summary. Results from the
fake data only show that the code works; they are not findings.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import schema as S
from .approach_a import match_a
from .approach_b import match_b
from .anomaly import agreement, flag_unusual
from .approach_c import edge_weights, match_c
from .learn import learn
from .roommate_types import roommate_types
from .clean import clean, format_log
from .load import encode, feature_matrix, load_responses, profile_matrix
from .matching import check_valid
from .scoring import explain_pair, pair_scores

DEFAULT_THRESHOLD = 0.7  # "good pair" line; fix before looking at real data

METHODS = {
    "A (greedy)": lambda c: match_a(c),
    "B (K-Means + greedy)": lambda c: match_b(c),
    "C (max-weight matching)": lambda c: match_c(c),
}
ABLATIONS = {
    "C full": dict(use_text=True, use_stay=True),
    "C without text": dict(use_text=False, use_stay=True),
    "C without stay weighting": dict(use_text=True, use_stay=False),
    "C without text or stay": dict(use_text=False, use_stay=False),
}


def summarise(matching, cohort, threshold=DEFAULT_THRESHOLD):
    """The Phase 1 measures, all on the questionnaire score c_ij."""
    C = pair_scores(feature_matrix(cohort))
    W, _, _ = edge_weights(cohort)
    scores = np.array([C[i, j] for i, j in matching.pairs])
    n = len(scores)
    return {
        "pairs": n,
        "singles": len(matching.singles),
        "mean_score": float(scores.mean()) if n else np.nan,
        "lowest_score": float(scores.min()) if n else np.nan,
        "share_good": float((scores >= threshold).mean()) if n else np.nan,
        "total_weight_w": float(sum(W[i, j] for i, j in matching.pairs)),
    }


def by_stay(matching, cohort):
    """Average pair score for students grouped by intended length of stay."""
    C = pair_scores(feature_matrix(cohort))
    rows = []
    for i, j in matching.pairs:
        for k in (i, j):
            rows.append({"stay": cohort["stay"].iloc[k], "score": C[i, j]})
    df = pd.DataFrame(rows)
    order = list(S.STAY_WEIGHT)
    out = df.groupby("stay")["score"].agg(["count", "mean", "min"]).reindex(order)
    return out.reset_index()


def worst_pairs(matching, cohort, k=5):
    X = feature_matrix(cohort)
    C = pair_scores(X)
    ids = cohort["student_id"].to_numpy()
    rows = []
    for i, j in sorted(matching.pairs, key=lambda p: C[p])[:k]:
        best, worst = explain_pair(X[i], X[j])
        rows.append({"pair": f"{ids[i]} + {ids[j]}", "gender": cohort["gender"].iloc[i],
                     "score": round(float(C[i, j]), 3),
                     "match_on": ", ".join(b[0] for b in best),
                     "differ_on": ", ".join(w[0] for w in worst)})
    return pd.DataFrame(rows)


def ratings_check(cohort):
    """Do respondents' 1-5 ratings of profiles A-E agree with c(respondent, profile)?

    Uses every respondent who answered the rating section, including those not paired.
    Returns (summary dict, long table of (student, profile, rating, score)).
    """
    X = feature_matrix(cohort)
    P = profile_matrix()
    Cp = pair_scores(X, P)  # shape (students, 5)
    rows = []
    for r in range(len(cohort)):
        for k, letter in enumerate("ABCDE"):
            rating = cohort[f"rating_{letter}"].iloc[r]
            if pd.notna(rating):
                rows.append({"student_id": cohort["student_id"].iloc[r], "profile": letter,
                             "rating": float(rating), "score": float(Cp[r, k])})
    long = pd.DataFrame(rows)
    rho, p = spearmanr(long["rating"], long["score"])
    per_person = []
    for _, g in long.groupby("student_id"):
        if g["rating"].nunique() > 1 and g["score"].nunique() > 1:
            per_person.append(spearmanr(g["rating"], g["score"])[0])
    per_person = np.array(per_person)
    summary = {
        "respondents": int(long["student_id"].nunique()),
        "ratings": int(len(long)),
        "spearman_pooled": float(rho),
        "p_value_pooled": float(p),
        "spearman_per_person_median": float(np.median(per_person)) if len(per_person) else np.nan,
        "share_people_positive": float((per_person > 0).mean()) if len(per_person) else np.nan,
    }
    return summary, long


def simulate(cohort, n, shift_prob=0.2, seed=0):
    """Larger simulated cohort: resample real rows per gender, then nudge some answers by +/-1.

    It has no free text, so C runs questionnaire-only on it. Ratings are not copied.
    """
    rng = np.random.default_rng(seed)
    pool = cohort[cohort["poolable"]]
    shares = pool["gender"].value_counts(normalize=True)
    parts = []
    for gender, share in shares.items():
        g = pool[pool["gender"] == gender]
        parts.append(g.sample(n=int(round(n * share)), replace=True, random_state=int(rng.integers(1 << 31))))
    sim = pd.concat(parts, ignore_index=True)
    for name in S.FEATURE_NAMES:
        lo, hi = S.FEATURES[name][2], S.FEATURES[name][3]
        mask = rng.random(len(sim)) < shift_prob
        step = rng.choice([-1, 1], size=len(sim))
        sim.loc[mask, name] = np.clip(sim.loc[mask, name] + step[mask], lo, hi)
    sim["text"] = ""
    sim["has_text"] = False
    sim["student_id"] = [f"SIM{i + 1:04d}" for i in range(len(sim))]
    return sim.reset_index(drop=True)


def timed(fn, cohort):
    t0 = time.perf_counter()
    m = fn(cohort)
    return m, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--tag", default="fake", help="results go to results/<tag>/")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--sizes", default="100,300,1000", help="simulated cohort sizes for the speed test")
    args = ap.parse_args()
    out = Path("results") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)

    encoded = encode(load_responses(args.csv))
    cohort, log = clean(encoded)
    print(format_log(log))
    not_paired = int((~cohort["poolable"]).sum())
    print(f"Not paired (gender 'Prefer not to say'): {not_paired}")
    print(f"Wrote a self-description: {int(cohort['has_text'].sum())} of {len(cohort)}\n")
    pd.DataFrame(log, columns=["step", "removed", "left"]).to_csv(out / "cleaning.csv", index=False)

    # 1. Main comparison of A, B and C on the survey cohort.
    rows, matchings = [], {}
    for name, fn in METHODS.items():
        m, secs = timed(fn, cohort)
        check_valid(m, cohort)
        matchings[name] = m
        rows.append({"method": name, **summarise(m, cohort, args.threshold), "seconds": secs,
                     **({"leftovers": m.info.get("leftovers")} if "leftovers" in m.info else {})})
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(out / "main_comparison.csv", index=False)
    print("Main comparison (pair scores are the questionnaire score c_ij):")
    print(main_tab.round(3).to_string(index=False), "\n")
    print("Text score method:", matchings["C (max-weight matching)"].info.get("text_method"), "\n")

    # 1b. Learned weights: what students' ratings say matters, judged on held-out respondents.
    learned = learn(cohort)
    learned["table"].to_csv(out / "learned_weights.csv", index=False)
    learned["cv"].to_csv(out / "learned_cv.csv", index=False)
    print("Learned weights (90% range from bootstrap over respondents):")
    print(learned["table"].round(3).to_string(index=False))
    cvs = learned["cv_summary"]
    print(f"Held-out agreement with ratings (Spearman, mean of {cvs['folds']} folds): "
          f"learned {cvs['spearman_learned_mean']:.3f} vs equal {cvs['spearman_equal_mean']:.3f}; "
          f"learned better in {cvs['learned_better_share']:.0%} of folds")
    m_learned = match_c(cohort, weights=learned["weights"])
    check_valid(m_learned, cohort)
    row = {"method": "C (learned weights)", **summarise(m_learned, cohort, args.threshold)}
    main_tab = pd.concat([main_tab, pd.DataFrame([row])], ignore_index=True)
    main_tab.to_csv(out / "main_comparison.csv", index=False)
    print("C with learned weights (scored with the fixed equal-weight c_ij):")
    print(pd.DataFrame([row]).round(3).to_string(index=False), "\n")

    # 1c. Unusual responses (Isolation Forest), checked against the trap questions.
    flagged = flag_unusual(encoded)
    flagged[["student_id", "anomaly_score", "unusual", "failed_trap"]].to_csv(out / "unusual.csv", index=False)
    agree = agreement(flagged)
    print("Isolation Forest vs trap questions:", json.dumps(
        {k: round(v, 3) if isinstance(v, float) else v for k, v in agree.items()}))
    unusual_ids = set(flagged.loc[flagged["unusual"], "student_id"])
    kept = cohort[~cohort["student_id"].isin(unusual_ids)].reset_index(drop=True)
    m_kept = match_c(kept)
    check_valid(m_kept, kept)
    print(f"C after also removing flagged responses ({len(cohort) - len(kept)} more removed):",
          json.dumps({k: round(v, 3) for k, v in summarise(m_kept, kept, args.threshold).items()}), "\n")

    # 1d. Roommate types found by K-Means.
    types_tab, _ = roommate_types(cohort)
    types_tab.to_csv(out / "roommate_types.csv", index=False)
    print("Roommate types (K-Means on lifestyle answers):")
    print(types_tab[["type", "students", "share", "description"]].round(2).to_string(index=False), "\n")

    # 2. Ablations of C.
    ab_rows = []
    for name, kw in ABLATIONS.items():
        m = match_c(cohort, **kw)
        check_valid(m, cohort)
        ab_rows.append({"setting": name, **summarise(m, cohort, args.threshold)})
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(out / "ablations.csv", index=False)
    print("Ablations of C:")
    print(ab.round(3).to_string(index=False), "\n")

    # 3. Ratings check.
    rc, long = ratings_check(cohort)
    long.to_csv(out / "ratings_long.csv", index=False)
    print("Ratings check:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rc.items()}), "\n")

    # 4. Breakdown by stay length, and worst pairs, for each method.
    stay_tabs, worst_tabs = [], []
    for name, m in matchings.items():
        stay_tabs.append(by_stay(m, cohort).assign(method=name))
        worst_tabs.append(worst_pairs(m, cohort).assign(method=name))
    stay = pd.concat(stay_tabs)
    stay.to_csv(out / "by_stay.csv", index=False)
    pd.concat(worst_tabs).to_csv(out / "worst_pairs.csv", index=False)
    print("By intended stay (mean pair score):")
    print(stay.pivot(index="stay", columns="method", values="mean").reindex(list(S.STAY_WEIGHT)).round(3), "\n")
    print("Worst pairs under C:")
    print(worst_pairs(matchings["C (max-weight matching)"], cohort).to_string(index=False), "\n")

    # 5. Simulated cohorts: quality and speed.
    sim_rows = []
    for n in [int(x) for x in args.sizes.split(",")]:
        sim = simulate(cohort, n)
        for name, fn in METHODS.items():
            m, secs = timed(fn, sim)
            check_valid(m, sim)
            sim_rows.append({"students": len(sim), "method": name,
                             **summarise(m, sim, args.threshold), "seconds": secs})
            print(f"  simulated n={len(sim):>4}  {name:<24} {secs:6.2f}s", flush=True)
    sim_tab = pd.DataFrame(sim_rows)
    sim_tab.to_csv(out / "simulated.csv", index=False)
    print("\nSimulated cohorts:")
    print(sim_tab[["students", "method", "mean_score", "lowest_score", "share_good", "seconds"]]
          .round(3).to_string(index=False))

    meta = {"source": args.csv, "threshold": args.threshold, "after_cleaning": len(cohort),
            "not_paired": not_paired, "with_text": int(cohort["has_text"].sum()),
            "text_method": matchings["C (max-weight matching)"].info.get("text_method"),
            "ratings": rc, "learned_weights": learned["weights"], "learned_cv": learned["cv_summary"],
            "unusual_vs_traps": agree}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved tables to {out}/")


if __name__ == "__main__":
    main()
