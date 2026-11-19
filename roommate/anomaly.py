"""Flag unusual (possibly careless or random) responses with an Isolation Forest.

This is unsupervised: it learns what normal answer patterns look like and flags the
rows that are easiest to isolate. It runs on every consented response BEFORE the trap
questions are applied, so we can check how well it agrees with the traps:
if it catches most trap failures, the flags on the remaining rows are worth a look.

The flags never remove anyone from the main results (the cleaning rules were fixed in
advance); they are reported, and used in one extra comparison.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import schema as S

CONTAMINATION = 0.05  # expected share of unusual responses; fixed in advance
COLUMNS = S.FEATURE_NAMES + ["messy_ok"] + [f"rating_{p}" for p in "ABCDE"]


def flag_unusual(encoded, seed=0):
    """Return a copy of the consented rows with 'anomaly_score' and 'unusual' columns.

    encoded: output of load.encode (before cleaning).
    Higher anomaly_score = more unusual.
    """
    df = encoded[encoded["consent"] == S.CONSENT_YES].copy()
    Z = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    Z = Z.fillna(Z.median())
    Z = StandardScaler().fit_transform(Z)
    model = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=seed)
    model.fit(Z)
    df["anomaly_score"] = -model.score_samples(Z)
    df["unusual"] = model.predict(Z) == -1
    df["failed_trap"] = (df["attention"] != S.ATTENTION_PASS) | ((df["tidiness"] >= 4) & (df["messy_ok"] >= 4))
    return df


def agreement(flagged):
    """How the Isolation Forest flags line up with the trap questions."""
    tab = pd.crosstab(flagged["failed_trap"], flagged["unusual"])
    tab = tab.reindex(index=[False, True], columns=[False, True], fill_value=0)
    caught = int(tab.loc[True, True])
    trap_total = int(tab.loc[True].sum())
    return {
        "responses": int(len(flagged)),
        "flagged_unusual": int(flagged["unusual"].sum()),
        "failed_traps": trap_total,
        "traps_also_flagged": caught,
        "flagged_but_passed_traps": int(tab.loc[False, True]),
        "share_of_trap_failures_caught": caught / trap_total if trap_total else np.nan,
    }
