"""Describe the "roommate types" that K-Means finds (a descriptive finding for slides).

Clusters all paired-eligible respondents together on the 9 lifestyle answers, then
names each cluster by the answers where it differs most from the average student.
"""

import numpy as np
import pandas as pd

from . import schema as S
from .approach_b import cluster
from .load import feature_matrix

HIGH_WORDS = {
    "bedtime": "late bedtime", "waketime": "late riser", "tidiness": "very tidy",
    "cleaning": "cleans often", "silence": "needs silence", "study_groups": "hosts study groups",
    "guests": "often has guests", "noise_ok": "fine with noise", "temperature": "likes it warm",
}
LOW_WORDS = {
    "bedtime": "early bedtime", "waketime": "early riser", "tidiness": "relaxed about mess",
    "cleaning": "cleans rarely", "silence": "fine studying with noise", "study_groups": "no study groups",
    "guests": "few guests", "noise_ok": "dislikes noise", "temperature": "likes it cool",
}


def roommate_types(cohort, seed=0, top=3):
    """Return (summary table, label per row of the poolable cohort)."""
    pool = cohort[cohort["poolable"]].reset_index(drop=True)
    X = feature_matrix(pool)
    labels = cluster(X, seed)
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1
    rows = []
    for lab in sorted(set(labels)):
        members = X[labels == lab]
        z = (members.mean(axis=0) - mean) / sd
        order = np.argsort(-np.abs(z))[:top]
        words = [(HIGH_WORDS if z[k] > 0 else LOW_WORDS)[S.FEATURE_NAMES[k]] for k in order]
        row = {"type": int(lab) + 1, "students": int(len(members)),
               "share": len(members) / len(X), "description": ", ".join(words)}
        row.update({name: float(v) for name, v in zip(S.FEATURE_NAMES, members.mean(axis=0))})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("students", ascending=False).reset_index(drop=True)
    return table, labels
