"""Streamlit demo: load a cohort, match it with approach A, B or C, show the pairs.

It also shows the three AI extras: weights learned from the students' 1-5 profile
ratings (C uses them when the sidebar box is ticked), the K-Means roommate types,
and an Isolation Forest that flags unusual responses, checked against the traps.
The sidebar has an on/off switch for each AI addition (text term, learned weights,
roommate types, unusual responses); all are on by default, like the command line.

Usage:  streamlit run roommate/demo_app.py

The fake cohort in data/fake/ is made-up practice data. Its results only show that
the code works; they are never reported as findings.

Streamlit is optional here: it is imported lazily, so the pure helpers below can be
imported and tested (and the evaluation code reused) when it is not installed.
"""

import sys
import time
from pathlib import Path

import pandas as pd

try:
    import streamlit as st
except Exception:  # not installed, or installed but broken: the helpers still work
    st = None

if not __package__:
    # `streamlit run roommate/demo_app.py` (and `python roommate/demo_app.py`) run this
    # file as a script, with no package context. Make the `roommate` package importable.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "roommate"

from . import schema as S
from .anomaly import agreement, flag_unusual
from .approach_a import match_a
from .approach_b import match_b
from .approach_c import match_c
from .clean import clean
from .evaluate import DEFAULT_THRESHOLD, summarise
from .learn import learn
from .load import encode, feature_matrix, load_responses
from .matching import check_valid
from .roommate_types import roommate_types
from .scoring import explain_pair, pair_scores

METHODS = {"A": match_a, "B": match_b, "C": match_c}
PAIR_COLUMNS = ["student_a", "student_b", "gender", "score", "match_on", "differ_on"]
DEFAULT_CSV = "data/fake/fake_responses.csv"


def load_cohort(csv_path):
    """Read a cohort CSV, encode the answers and clean the rows; returns the clean table."""
    cohort, _log = clean(encode(load_responses(csv_path)))
    return cohort


def load_encoded(csv_path):
    """Read a cohort CSV and encode the answers WITHOUT cleaning.

    The unusual-response detector runs before the cleaning rules are applied, so it
    needs this version of the table (non-consenting rows are still in it).
    """
    return encode(load_responses(csv_path))


def split_single_rooms(cohort, n_total):
    """Share n_total single rooms over the gender pools as evenly as possible.

    Returns a dict such as {"Male": 3, "Female": 2}. Each pool takes at most as many
    single rooms as it has students, and n_total itself is capped at the pool size.
    """
    sizes = {g: int(((cohort["gender"] == g) & cohort["poolable"]).sum())
             for g in S.GENDERS_POOLABLE}
    genders = [g for g in S.GENDERS_POOLABLE if sizes[g] > 0]
    if not genders:
        return {}
    n_total = max(0, min(int(n_total), sum(sizes[g] for g in genders)))
    base = n_total // len(genders)
    split = {g: min(base, sizes[g]) for g in genders}
    spare = n_total - sum(split.values())
    for gender in genders:  # the remainder goes to the first pool with room
        while spare > 0 and split[gender] < sizes[gender]:
            split[gender] += 1
            spare -= 1
        if spare == 0:
            break
    return split


def learned_weights(cohort):
    """Learn feature weights from the students' 1-5 profile ratings (slow part kept small).

    Returns a dict with `weights` (feature -> weight, summing to 1), `table` (one row
    per question, sorted by learned weight) and `cv_summary` (held-out agreement with
    the ratings, learned weights vs equal weights).
    """
    result = learn(cohort, n_boot=100)  # fewer bootstrap refits than the report run
    return {"weights": result["weights"], "table": result["table"],
            "cv_summary": result["cv_summary"]}


def roommate_type_table(cohort):
    """The K-Means roommate-type summary: type, size, share, description, feature means."""
    table, _labels = roommate_types(cohort)
    return table


def unusual_report(encoded):
    """Flag unusual responses before cleaning; returns (flagged table, agreement dict).

    The flagged table has one row per consented response. `agreement` compares the
    flags with the trap questions, to show how many trap failures the flags caught.
    """
    flagged = flag_unusual(encoded)
    table = flagged[["student_id", "anomaly_score", "unusual", "failed_trap"]].copy()
    return table, agreement(flagged)


def recommend(cohort, method="C", single_rooms=None, threshold=DEFAULT_THRESHOLD,
              weights=None, use_text=True):
    """Match the cohort with one approach and return (pairs table, summary dict).

    Scores are the questionnaire pair score c_ij. `match_on` names the two features
    that help each pair most and `differ_on` the two that hurt it most. `weights` and
    `use_text` reach approach C only; A and B ignore them.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {sorted(METHODS)}.")
    if method == "C":
        matching = match_c(cohort, single_rooms=single_rooms, weights=weights,
                           use_text=use_text)
    else:
        matching = METHODS[method](cohort, single_rooms=single_rooms)
    check_valid(matching, cohort)

    X = feature_matrix(cohort)
    C = pair_scores(X)
    ids = cohort["student_id"].to_numpy()
    genders = cohort["gender"].to_numpy()
    rows = []
    for i, j in sorted(matching.pairs, key=lambda pair: -C[pair]):
        best, worst = explain_pair(X[i], X[j])
        rows.append({"student_a": ids[i], "student_b": ids[j], "gender": genders[i],
                     "score": round(float(C[i, j]), 3),
                     "match_on": ", ".join(name for name, _ in best),
                     "differ_on": ", ".join(name for name, _ in worst)})
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)

    stats = summarise(matching, cohort, threshold)
    summary = {"method": method, "pairs": stats["pairs"], "singles": stats["singles"],
               "mean_score": stats["mean_score"], "lowest_score": stats["lowest_score"],
               "share_good": stats["share_good"]}
    return pairs, summary


def _comparison_row(method, matching, cohort, threshold, seconds):
    """One row of the method comparison: validity check, measures and running time."""
    check_valid(matching, cohort)
    stats = summarise(matching, cohort, threshold)
    return {"method": method, "pairs": stats["pairs"], "singles": stats["singles"],
            "mean_score": stats["mean_score"], "lowest_score": stats["lowest_score"],
            "share_good": stats["share_good"], "seconds": seconds}


def compare_methods(cohort, single_rooms=None, threshold=DEFAULT_THRESHOLD,
                    weights=None, use_text=True):
    """Run A, B and C on the same cohort; returns one row of measures per method.

    With `weights`, a fourth row runs C with the learned weights ("C (learned
    weights)"). `use_text` controls the free-text term in C (A and B ignore it).
    Every row still places the same students, so the number of pairs and single rooms
    adds up to the poolable count. All rows are scored with the fixed equal-weight
    c_ij, so the choices can be compared fairly.
    """
    rows = []
    for method, match_fn in METHODS.items():  # the dict keeps the A, B, C order
        start = time.perf_counter()
        if method == "C":
            matching = match_c(cohort, single_rooms=single_rooms, use_text=use_text)
        else:
            matching = match_fn(cohort, single_rooms=single_rooms)
        rows.append(_comparison_row(method, matching, cohort, threshold,
                                    time.perf_counter() - start))
    if weights is not None:
        start = time.perf_counter()
        matching = match_c(cohort, single_rooms=single_rooms, weights=weights,
                           use_text=use_text)
        rows.append(_comparison_row("C (learned weights)", matching, cohort, threshold,
                                    time.perf_counter() - start))
    return pd.DataFrame(rows)


def main():
    """Draw the Streamlit page. Only called when this file is run as a script."""
    st.set_page_config(page_title="Roommate matching demo", layout="wide")
    st.title("Roommate matching demo")
    st.write("Pair students by their lifestyle answers, one gender pool at a time, "
             "and compare approaches A, B and C on the same cohort.")

    with st.sidebar:
        csv_path = st.text_input("Cohort CSV path", DEFAULT_CSV)
        st.caption("data/fake/fake_responses.csv is made-up practice data. "
                   "Its results are not findings.")
        method = st.radio("Approach", list(METHODS), index=2)
        n_single = st.number_input("Single rooms in total", min_value=0, value=4, step=1)
        threshold = st.slider("Good-pair threshold", 0.0, 1.0, float(DEFAULT_THRESHOLD), 0.05)
        st.markdown("**AI additions**")
        use_text = st.checkbox("Use the free-text term in C (neural text model)", value=True)
        use_learned = st.checkbox("Learn weights from students' ratings (C only)", value=True)
        show_types = st.checkbox("Show roommate types (K-Means)", value=True)
        show_anomaly = st.checkbox("Show unusual responses (Isolation Forest)", value=True)
        run = st.button("Recommend pairs")

    if not run:
        return
    try:
        cohort = load_cohort(csv_path)
    except Exception as error:  # a wrong path or a malformed CSV should not crash the page
        st.error(f"Could not load {csv_path!r}: {error}")
        return

    st.caption("AI additions: " + ", ".join(
        f"{name}={'on' if on else 'off'}"
        for name, on in (("text", use_text), ("learned", use_learned),
                         ("types", show_types), ("anomaly", show_anomaly))))

    learned, weights = None, None
    if use_learned:
        try:
            learned = learned_weights(cohort)
            weights = learned["weights"]
        except Exception as error:  # the demo still works with the equal weights
            st.warning(f"Could not learn weights from the ratings: {error}")

    single_rooms = split_single_rooms(cohort, n_single)
    pairs, summary = recommend(cohort, method, single_rooms, threshold,
                               weights=weights, use_text=use_text)
    st.caption(f"{len(cohort)} usable responses; single rooms: {single_rooms}")

    pairs_col, singles_col, mean_col, good_col = st.columns(4)
    pairs_col.metric("Pairs", summary["pairs"])
    singles_col.metric("Single rooms", summary["singles"])
    mean_col.metric("Mean score", f"{summary['mean_score']:.2f}")
    good_col.metric("Share of good pairs", f"{summary['share_good']:.0%}")

    st.subheader(f"Pairs from approach {method}")
    st.dataframe(pairs, use_container_width=True)

    st.subheader("Top contributing features")
    st.write("`match_on` lists the two features that fit best; "
             "`differ_on` the two that differ most.")
    st.dataframe(pairs[["student_a", "student_b", "match_on", "differ_on"]],
                 use_container_width=True)

    if learned is not None:
        st.subheader("What matters to students (learned weights)")
        st.write("Weights learned from the 1-5 profile ratings with non-negative least "
                 "squares, compared with the equal weights used by default.")
        st.dataframe(learned["table"].round(3), use_container_width=True)
        st.bar_chart(learned["table"].set_index("question")[["learned_weight", "equal_weight"]])
        cvs = learned["cv_summary"]
        st.caption(f"Held-out agreement with the ratings (Spearman, mean of {cvs['folds']} "
                   f"folds): learned {cvs['spearman_learned_mean']:.3f} vs equal "
                   f"{cvs['spearman_equal_mean']:.3f}; learned better in "
                   f"{cvs['learned_better_share']:.0%} of folds.")

    st.subheader("Approaches A, B and C on this cohort")
    comparison = compare_methods(cohort, single_rooms, threshold, weights=weights,
                                 use_text=use_text)
    st.bar_chart(comparison.set_index("method")[["mean_score", "lowest_score", "share_good"]])
    st.dataframe(comparison.round(3), use_container_width=True)

    if show_types:
        st.subheader("Roommate types (K-Means)")
        try:
            types_table = roommate_type_table(cohort)
        except Exception as error:  # a section that fails should not hide the rest of the page
            st.warning(f"Could not describe roommate types: {error}")
        else:
            st.dataframe(types_table.round(2), use_container_width=True)

    if show_anomaly:
        st.subheader("Unusual responses (Isolation Forest)")
        try:
            encoded = load_encoded(csv_path)  # before cleaning, so the traps are still visible
            flagged, agree = unusual_report(encoded)
        except Exception as error:  # the flags are extra information, not a core result
            st.warning(f"Could not flag unusual responses: {error}")
        else:
            flagged_col, traps_col, caught_col = st.columns(3)
            flagged_col.metric("Flagged unusual", f"{agree['flagged_unusual']} of {agree['responses']}")
            traps_col.metric("Failed trap questions", agree["failed_traps"])
            caught_col.metric("Trap failures also flagged", agree["traps_also_flagged"])
            share = agree["share_of_trap_failures_caught"]
            share_text = "n/a" if pd.isna(share) else f"{share:.0%}"
            st.caption(f"The flags caught {share_text} of the failed trap questions. "
                       "They never remove anyone from the main results; they are reported here.")
            st.dataframe(flagged.sort_values("anomaly_score", ascending=False).round(3),
                         use_container_width=True)


if __name__ == "__main__":
    if st is None:
        print("Streamlit is not installed. Install it with: pip install streamlit")
        print("Then run: streamlit run roommate/demo_app.py")
    else:
        main()
