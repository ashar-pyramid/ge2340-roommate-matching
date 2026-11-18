"""Streamlit demo: load a cohort, match it with approach A, B or C, show the pairs.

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
from .approach_a import match_a
from .approach_b import match_b
from .approach_c import match_c
from .clean import clean
from .evaluate import DEFAULT_THRESHOLD, summarise
from .load import encode, feature_matrix, load_responses
from .matching import check_valid
from .scoring import explain_pair, pair_scores

METHODS = {"A": match_a, "B": match_b, "C": match_c}
PAIR_COLUMNS = ["student_a", "student_b", "gender", "score", "match_on", "differ_on"]
DEFAULT_CSV = "data/fake/fake_responses.csv"


def load_cohort(csv_path):
    """Read a cohort CSV, encode the answers and clean the rows; returns the clean table."""
    cohort, _log = clean(encode(load_responses(csv_path)))
    return cohort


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


def recommend(cohort, method="C", single_rooms=None, threshold=DEFAULT_THRESHOLD):
    """Match the cohort with one approach and return (pairs table, summary dict).

    Scores are the questionnaire pair score c_ij. `match_on` names the two features
    that help each pair most and `differ_on` the two that hurt it most.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {sorted(METHODS)}.")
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


def compare_methods(cohort, single_rooms=None, threshold=DEFAULT_THRESHOLD):
    """Run A, B and C on the same cohort; returns one row of measures per method."""
    rows = []
    for method, match_fn in METHODS.items():  # the dict keeps the A, B, C order
        start = time.perf_counter()
        matching = match_fn(cohort, single_rooms=single_rooms)
        seconds = time.perf_counter() - start
        check_valid(matching, cohort)
        stats = summarise(matching, cohort, threshold)
        rows.append({"method": method, "pairs": stats["pairs"], "singles": stats["singles"],
                     "mean_score": stats["mean_score"], "lowest_score": stats["lowest_score"],
                     "share_good": stats["share_good"], "seconds": seconds})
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
        run = st.button("Recommend pairs")

    if not run:
        return
    try:
        cohort = load_cohort(csv_path)
    except Exception as error:  # a wrong path or a malformed CSV should not crash the page
        st.error(f"Could not load {csv_path!r}: {error}")
        return

    single_rooms = split_single_rooms(cohort, n_single)
    pairs, summary = recommend(cohort, method, single_rooms, threshold)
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

    st.subheader("Approaches A, B and C on this cohort")
    comparison = compare_methods(cohort, single_rooms, threshold)
    st.bar_chart(comparison.set_index("method")[["mean_score", "lowest_score", "share_good"]])
    st.dataframe(comparison.round(3), use_container_width=True)


if __name__ == "__main__":
    if st is None:
        print("Streamlit is not installed. Install it with: pip install streamlit")
        print("Then run: streamlit run roommate/demo_app.py")
    else:
        main()
