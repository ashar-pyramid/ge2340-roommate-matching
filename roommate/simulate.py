"""Generate a SIMULATED cohort of survey responses, in the Google Sheets export format.

The real survey did not collect responses, so the evaluation runs on this
simulated cohort instead. It is more realistic than `fake.py` (lifestyle
personas, varied self-descriptions, respondent-specific rating behaviour), but it
is still made up. Anything computed from it must be reported as a result on
SIMULATED data, never as survey findings.

How it is built (state this in the report):
- Each student belongs to one of six lifestyle personas (e.g. early-bird studier,
  night-owl gamer). Five hidden traits (chronotype, order, sociability, noise
  sensitivity, temperature) are drawn around the persona's centre, and the
  questionnaire answers are noisy readings of those traits.
- About half write a self-description. It is assembled from phrase pools that
  reflect the hidden traits, and sometimes mentions things the questionnaire
  does not ask (light sleeper, cooking, smoking, music), which also affect ratings.
- Each student rates profiles A-E. A rating is driven by how close the profile is
  to the student, using the student's OWN importance weights (sleep and tidiness
  matter most on average, temperature least), plus a personal leniency bias and noise.
- Data-quality problems are injected: failed attention checks, straight-liners,
  a duplicate submission and a non-consent row, so cleaning has real work to do.

Usage:  python -m roommate.simulate --n 120 --out data/simulated/simulated_cohort.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S

LIKERT = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]

# Persona centres for the hidden traits (roughly -1.5 .. 1.5) and their share of the cohort.
# traits: night (late sleeper), order (tidy), social, sens (noise-sensitive), warm (likes warm room)
PERSONAS = {
    "early_studier": (dict(night=-1.2, order=0.9, social=-0.8, sens=1.0, warm=-0.3), 0.20),
    "night_gamer":   (dict(night=1.3, order=-0.8, social=0.3, sens=-1.0, warm=-0.6), 0.17),
    "social_host":   (dict(night=0.6, order=-0.2, social=1.4, sens=-0.8, warm=0.0), 0.16),
    "balanced":      (dict(night=0.0, order=0.0, social=0.0, sens=0.0, warm=0.0), 0.25),
    "tidy_private":  (dict(night=0.3, order=1.3, social=-1.1, sens=0.7, warm=0.5), 0.12),
    "relaxed_owl":   (dict(night=1.0, order=-1.1, social=-0.3, sens=-0.3, warm=0.6), 0.10),
}

PHRASES = {
    "night": {
        -1: ["I'm an early bird and usually in bed before 11.",
             "I go to sleep early because I have morning classes most days.",
             "I like to wake up early and go to the gym before class."],
        0: ["My sleep schedule is pretty normal, around midnight.",
            "I sleep around 12 but can adjust if my roommate needs."],
        1: ["I'm a night owl, I usually study or game until 2am.",
            "I often stay up late working on assignments.",
            "Honestly my best hours are after midnight."],
    },
    "order": {
        -1: ["I'm not the tidiest person but I clean up eventually.",
             "A bit of mess doesn't bother me.",
             "I'm quite relaxed about the room being messy."],
        0: ["I keep things reasonably clean.", "I tidy up once or twice a week."],
        1: ["I like the room clean and organised, I clean every few days.",
            "Clutter stresses me out, so I keep my desk spotless.",
            "I'm quite particular about cleanliness."],
    },
    "social": {
        -1: ["I'm introverted and mostly keep to myself.",
             "I prefer a quiet room and rarely bring friends over.",
             "I value my privacy and personal space."],
        0: ["I'm friendly but don't need to hang out all the time.",
            "Sometimes I have a friend over, but not often."],
        1: ["I'm very social and love having friends round.",
            "I often host study groups and movie nights.",
            "I'd love a roommate I can chat and hang out with."],
    },
}
# Things the questionnaire does not ask about; each nudges how others rate this person.
EXTRAS = [
    ("light", "I'm a light sleeper, so noise at night really wakes me up."),
    ("cook", "I like cooking and sharing food."),
    ("music", "I play guitar and listen to music a lot."),
    ("smoke", "I smoke occasionally, but never inside the room."),
    ("respect", "I think communication and respect are the most important things."),
    ("away", "I go home most weekends."),
]


def _scale(rng, centre, spread=0.8, low=1, high=5):
    return int(np.clip(np.rint(centre + rng.normal(0, spread)), low, high))


def _level(x):
    return -1 if x < -0.45 else (1 if x > 0.45 else 0)


def _answers(rng, t):
    """Noisy questionnaire answers (1-5 codes; temperature 1-3) from hidden traits."""
    bed = _scale(rng, 3 + 1.2 * t["night"])
    return dict(
        bedtime=bed,
        waketime=_scale(rng, 2.6 + 1.0 * t["night"], 0.7),
        tidiness=_scale(rng, 3 + 1.2 * t["order"]),
        cleaning=_scale(rng, 2.9 + 1.0 * t["order"], 0.8),
        messy_ok=_scale(rng, 3 - 1.1 * t["order"], 0.8),
        silence=_scale(rng, 3 + 0.8 * t["sens"] - 0.4 * t["social"]),
        study_groups=_scale(rng, 2.4 + 1.0 * t["social"]),
        guests=_scale(rng, 2.8 + 1.2 * t["social"]),
        noise_ok=_scale(rng, 3 - 1.0 * t["sens"] + 0.3 * t["social"]),
        temperature=_scale(rng, 1.8 + 0.6 * t["warm"], 0.6, 1, 3),
    )


def _text(rng, t, extras):
    parts = [rng.choice(PHRASES[k][_level(t[k])]) for k in ("night", "order", "social")
             if rng.random() < 0.8]
    parts += [txt for key, txt in EXTRAS if key in extras]
    if not parts:
        parts = [rng.choice(PHRASES["social"][_level(t["social"])])]
    rng.shuffle(parts)
    return " ".join(parts)


def _ratings(rng, ans, imp, bias, extras):
    """Ratings 1-5 for profiles A-E, from the student's own weighted distance to each profile."""
    out = []
    for letter in "ABCDE":
        p = S.PROFILES[letter]
        dist = 0.0
        for f in S.FEATURE_NAMES:
            span = 2 if f == "temperature" else 4
            dist += imp[f] * abs(ans[f] - p[f]) / span
        dist /= sum(imp.values())                     # 0 = identical, 1 = opposite
        if "light" in extras:                         # light sleepers dislike noisy profiles extra
            dist += 0.15 * (p["noise_ok"] - 1) / 4
        out.append(int(np.clip(np.rint(5 - 6.5 * dist + bias + rng.normal(0, 0.6)), 1, 5)))
    return out


def make_simulated(n=120, seed=2340):
    rng = np.random.default_rng(seed)
    names = list(PERSONAS)
    shares = np.array([PERSONAS[k][1] for k in names])
    bed_opts, wake_opts, temp_opts = list(S.BEDTIME_CODE), list(S.WAKETIME_CODE), list(S.TEMPERATURE_CODE)
    # Average importance of each feature when people judge a roommate (sleep and tidiness first).
    base_imp = dict(bedtime=1.6, waketime=1.0, tidiness=1.4, cleaning=1.1, silence=1.0,
                    study_groups=0.6, guests=1.0, noise_ok=1.2, temperature=0.4)
    rows = []
    for _ in range(n):
        persona = names[rng.choice(len(names), p=shares / shares.sum())]
        centre = PERSONAS[persona][0]
        t = {k: centre[k] + rng.normal(0, 0.55) for k in centre}
        ans = _answers(rng, t)
        extras = {key for key, _ in EXTRAS if rng.random() < 0.12}
        if t["sens"] > 0.8 and rng.random() < 0.5:
            extras.add("light")
        imp = {f: max(0.1, w * rng.lognormal(0, 0.35)) for f, w in base_imp.items()}
        bias = rng.normal(0, 0.45)                    # some people rate everyone higher
        row = {
            "Timestamp": "SIMULATED",
            S.CONSENT: S.CONSENT_YES,
            S.GENDER: rng.choice(["Male", "Female", "Prefer not to say"], p=[0.47, 0.50, 0.03]),
            S.STAY: rng.choice(list(S.STAY_WEIGHT), p=[0.22, 0.48, 0.30]),
            S.YEAR: rng.choice(["Year 1", "Year 2", "Year 3", "Year 4", "Year 5 or above", "Postgraduate"],
                               p=[0.38, 0.24, 0.17, 0.11, 0.03, 0.07]),
            S.BEDTIME: bed_opts[ans["bedtime"] - 1],
            S.WAKETIME: wake_opts[ans["waketime"] - 1],
            S.TIDINESS: ans["tidiness"],
            S.CLEANING: ans["cleaning"],
            S.MESSY_OK: ans["messy_ok"],
            S.SILENCE: ans["silence"],
            S.STUDY_GROUPS: ans["study_groups"],
            S.ATTENTION: S.ATTENTION_PASS,
            S.GUESTS: ans["guests"],
            S.NOISE_OK: ans["noise_ok"],
            S.TEMPERATURE: temp_opts[ans["temperature"] - 1],
            S.TEXT: _text(rng, t, extras) if rng.random() < 0.5 else "",
        }
        for prefix, r in zip(S.PROFILE_PREFIXES, _ratings(rng, ans, imp, bias, extras)):
            row[f"{prefix} (simulated)"] = r
        rows.append(row)

    df = pd.DataFrame(rows)
    # Data-quality problems for the cleaning step.
    bad = rng.choice(n, size=9, replace=False)
    for i in bad[:5]:                                 # failed the attention check
        df.loc[i, S.ATTENTION] = rng.choice(LIKERT[:4])
    for i in bad[5:8]:                                # contradictory tidiness answers
        df.loc[i, S.TIDINESS] = 5
        df.loc[i, S.MESSY_OK] = 5
    i = bad[8]                                        # straight-liner: all 3s, careless
    for q in (S.TIDINESS, S.CLEANING, S.MESSY_OK, S.SILENCE, S.STUDY_GROUPS, S.GUESTS, S.NOISE_OK):
        df.loc[i, q] = 3
    for prefix in S.PROFILE_PREFIXES:
        df.loc[i, f"{prefix} (simulated)"] = 3
    good = next(j for j in range(n) if j not in set(bad))
    df = pd.concat([df, df.iloc[[good]]], ignore_index=True)   # duplicate submission
    no = {c: "" for c in df.columns}
    no.update({"Timestamp": "SIMULATED", S.CONSENT: "No"})
    return pd.concat([df, pd.DataFrame([no])], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2340)
    ap.add_argument("--out", default="data/simulated/simulated_cohort.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_simulated(args.n, args.seed).to_csv(out, index=False)
    print(f"Wrote {args.n} simulated students (plus a duplicate and a non-consent row) to {out}")


if __name__ == "__main__":
    main()
