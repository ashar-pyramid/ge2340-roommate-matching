"""Load, clean and match a cohort, then print the pairs and a short summary.

Usage:
    python -m roommate.run data/fake/fake_responses.csv --method A
    python -m roommate.run data/raw/responses.csv --method C --single-rooms "Male=3,Female=2"
"""

import argparse

import numpy as np

from . import progress, schema as S
from .approach_a import match_a
from .approach_b import match_b
from .approach_c import match_c
from .clean import clean, format_log
from .load import encode, feature_matrix, load_responses
from .matching import check_valid, parse_single_rooms
from .scoring import explain_pair, pair_scores

METHODS = {"A": match_a, "B": match_b, "C": match_c}


def summarise(matching, C, threshold=0.7):
    scores = np.array([C[i, j] for i, j in matching.pairs])
    return {
        "pairs": len(scores),
        "singles": len(matching.singles),
        "mean": float(scores.mean()) if len(scores) else float("nan"),
        "lowest": float(scores.min()) if len(scores) else float("nan"),
        "share_good": float((scores >= threshold).mean()) if len(scores) else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--method", choices=sorted(METHODS), default="A")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--show", type=int, default=10, help="how many pairs to print")
    ap.add_argument("--single-rooms", type=parse_single_rooms, default={},
                    metavar="GENDER=COUNT[,GENDER=COUNT]",
                    help='single rooms per gender, e.g. "Male=3,Female=2"')
    ap.add_argument("--no-text", action="store_true",
                    help="run approach C without the free-text term (A and B ignore it)")
    ap.add_argument("--log", default=None, help="also save the per-step counts to this CSV")
    args = ap.parse_args()

    progress.reset()
    cohort, log = clean(encode(load_responses(args.csv)))
    print(format_log(log))
    print(f"Not paired (gender 'Prefer not to say'): {int((~cohort['poolable']).sum())}\n")

    if args.method == "C":
        matching = match_c(cohort, single_rooms=args.single_rooms, use_text=not args.no_text)
        print(f"Text term: {'off' if args.no_text else 'on'}\n")
    else:
        matching = METHODS[args.method](cohort, single_rooms=args.single_rooms)
    check_valid(matching, cohort)
    X = feature_matrix(cohort)
    C = pair_scores(X)
    ids, genders = cohort["student_id"].to_numpy(), cohort["gender"].to_numpy()

    print(f"Approach {args.method}: best and worst pairs")
    ranked = sorted(matching.pairs, key=lambda p: -C[p])
    shown = ranked[: args.show // 2] + ranked[-(args.show - args.show // 2):]
    for i, j in shown:
        best, worst = explain_pair(X[i], X[j])
        print(f"  {ids[i]} + {ids[j]} ({genders[i]:<6}) score {C[i, j]:.2f}"
              f"  | match on {best[0][0]}, {best[1][0]}  | differ on {worst[0][0]}")
    if matching.singles:
        print("  Single rooms:", ", ".join(ids[i] for i in matching.singles))

    s = summarise(matching, C, args.threshold)
    print(f"\nPairs {s['pairs']}, singles {s['singles']}, mean score {s['mean']:.3f}, "
          f"lowest {s['lowest']:.3f}, share >= {args.threshold}: {s['share_good']:.0%}")

    print("\nPer-step counts:")
    print(progress.format_table())
    if args.log:
        print(f"\nSaved the counts to {progress.write_csv(args.log)}")


if __name__ == "__main__":
    main()
