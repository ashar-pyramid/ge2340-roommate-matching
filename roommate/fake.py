"""Generate MADE-UP practice responses in the same format as the Google Sheets export.

This data is only for building and testing the code. It is not survey data and
its numbers must never be reported as results.

Usage:  python -m roommate.fake --n 100 --out data/fake/fake_responses.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S

LIKERT = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]

TEXT_BITS = {
    "early": "I usually sleep early and like a quiet room at night.",
    "late": "I am a night owl and often stay up late.",
    "tidy": "I keep my things neat and clean regularly.",
    "relaxed": "I am fairly relaxed about tidiness.",
    "social": "I enjoy having friends over and chatting.",
    "quiet": "I prefer a calm room and mostly keep to myself.",
}


def _scale(rng, centre, spread=0.9, low=1, high=5):
    return int(np.clip(np.rint(centre + rng.normal(0, spread)), low, high))


def _pick(options, code):
    return options[int(code) - 1]


def make_fake(n=100, seed=0):
    """Return a DataFrame whose columns match the live form's question titles."""
    rng = np.random.default_rng(seed)
    bed_opts, wake_opts, temp_opts = list(S.BEDTIME_CODE), list(S.WAKETIME_CODE), list(S.TEMPERATURE_CODE)
    rows = []
    for _ in range(n):
        # Three hidden traits drive related answers, so the fake data has realistic structure.
        night = rng.normal(0, 1)    # night owl vs early bird
        order = rng.normal(0, 1)    # tidy vs relaxed
        social = rng.normal(0, 1)   # social vs private
        bed = _scale(rng, 3 + 1.1 * night)
        tidy = _scale(rng, 3 + 1.1 * order)
        row = {
            "Timestamp": "2026/11/18 12:00:00",
            S.CONSENT: S.CONSENT_YES,
            S.GENDER: rng.choice(["Male", "Female", "Prefer not to say"], p=[0.48, 0.48, 0.04]),
            S.STAY: rng.choice(list(S.STAY_WEIGHT), p=[0.2, 0.45, 0.35]),
            S.YEAR: rng.choice(["Year 1", "Year 2", "Year 3", "Year 4", "Year 5 or above", "Postgraduate"],
                               p=[0.35, 0.25, 0.2, 0.12, 0.03, 0.05]),
            S.BEDTIME: _pick(bed_opts, bed),
            S.WAKETIME: _pick(wake_opts, _scale(rng, bed - 0.3)),
            S.TIDINESS: tidy,
            S.CLEANING: _scale(rng, tidy - 0.3),
            S.MESSY_OK: _scale(rng, 6 - tidy, 0.7),
            S.SILENCE: _scale(rng, 3 - 0.9 * social),
            S.STUDY_GROUPS: _scale(rng, 2.5 + 0.9 * social),
            S.ATTENTION: "Strongly Agree",
            S.GUESTS: _scale(rng, 3 + 1.1 * social),
            S.NOISE_OK: _scale(rng, 3 + 0.6 * social + 0.5 * night),
            S.TEMPERATURE: _pick(temp_opts, _scale(rng, 2, 0.8, 1, 3)),
            S.TEXT: "",
        }
        if rng.random() < 0.4:
            bits = [TEXT_BITS["late" if night > 0 else "early"],
                    TEXT_BITS["tidy" if order > 0 else "relaxed"],
                    TEXT_BITS["social" if social > 0 else "quiet"]]
            row[S.TEXT] = " ".join(rng.permutation(bits))
        # Fake ratings: a noisy guess of how much this person would like each profile.
        me = np.array([night, order, social])
        for prefix, prof in zip(S.PROFILE_PREFIXES, "ABCDE"):
            p = S.PROFILES[prof]
            them = np.array([(p["bedtime"] - 3) / 1.5, (p["tidiness"] - 3) / 1.5, (p["guests"] - 3) / 1.5])
            fit = 5 - 0.8 * np.abs(me - them).sum()
            row[f"{prefix} (fake profile text)"] = _scale(rng, fit, 0.8)
        rows.append(row)

    df = pd.DataFrame(rows)
    # Add a few bad rows so the cleaning step has something to catch.
    k = max(1, n // 20)
    idx = rng.choice(n, size=2 * k, replace=False)
    for i in idx[:k]:
        df.loc[i, S.ATTENTION] = rng.choice(LIKERT[:4])
    for i in idx[k:]:
        df.loc[i, S.TIDINESS] = 5
        df.loc[i, S.MESSY_OK] = 5
    good = next(i for i in range(n) if i not in set(idx))
    df = pd.concat([df, df.iloc[[good]]], ignore_index=True)  # one duplicate submission
    no = {c: "" for c in df.columns}
    no.update({"Timestamp": "2026/11/18 12:00:00", S.CONSENT: "No"})
    return pd.concat([df, pd.DataFrame([no])], ignore_index=True)  # one non-consent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/fake/fake_responses.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_fake(args.n, args.seed).to_csv(out, index=False)
    print(f"Wrote {args.n} made-up students (plus test rows) to {out}")


if __name__ == "__main__":
    main()
