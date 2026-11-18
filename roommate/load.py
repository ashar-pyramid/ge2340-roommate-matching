"""Load a Google Sheets CSV export and turn answers into numbers."""

import re

import numpy as np
import pandas as pd

from . import progress, schema as S


def _norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _find_column(columns, title):
    """Find the column for a question, ignoring spacing and case. Returns None if absent."""
    target = _norm(title)
    for col in columns:
        if _norm(col) == target or _norm(col).startswith(target):
            return col
    return None


def _require(columns, title):
    col = _find_column(columns, title)
    if col is None:
        raise KeyError(f"The CSV has no column for the question: {title!r}")
    return col


def load_responses(path):
    """Read the raw CSV and return a tidy table with short column names.

    Answers are kept as text here; `encode` turns them into numbers.
    The timestamp column (if any) is dropped, and each row gets an anonymous id.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = raw.columns
    out = pd.DataFrame(index=raw.index)
    out["consent"] = raw[_require(cols, S.CONSENT)]
    out["gender"] = raw[_require(cols, S.GENDER)]
    out["stay"] = raw[_require(cols, S.STAY)]
    out["year"] = raw[_require(cols, S.YEAR)]
    for name, (question, _, _, _) in S.FEATURES.items():
        out[name] = raw[_require(cols, question)]
    out["messy_ok"] = raw[_require(cols, S.MESSY_OK)]
    out["attention"] = raw[_require(cols, S.ATTENTION)]
    text_col = _find_column(cols, S.TEXT)
    out["text"] = raw[text_col].str.strip() if text_col else ""
    for prefix in S.PROFILE_PREFIXES:
        letter = prefix[len("Profile ")]
        out[f"rating_{letter}"] = raw[_require(cols, prefix)]
    out.insert(0, "student_id", [f"S{i + 1:03d}" for i in range(len(out))])
    out = out.reset_index(drop=True)
    progress.record("load responses", rows=len(out), csv_columns=len(cols))
    return out


def _encode_column(values, coding):
    if coding == "scale":
        return pd.to_numeric(values, errors="coerce")
    return values.map(coding)


def encode(df):
    """Return a copy with numeric feature columns, stay weight s, and numeric ratings.

    Rows that did not consent (and so have empty answers) get NaN; cleaning removes them.
    """
    out = df.copy()
    for name, (_, coding, _, _) in S.FEATURES.items():
        out[name] = _encode_column(df[name], coding)
    out["messy_ok"] = pd.to_numeric(df["messy_ok"], errors="coerce")
    out["s"] = df["stay"].map(S.STAY_WEIGHT)
    for letter in "ABCDE":
        out[f"rating_{letter}"] = pd.to_numeric(df[f"rating_{letter}"], errors="coerce")
    out["has_text"] = df["text"].str.len() > 0
    progress.record("encode answers", rows=len(out), with_text=int(out["has_text"].sum()))
    return out


def feature_matrix(df):
    """The 9 lifestyle features as a float array, one row per student."""
    return df[S.FEATURE_NAMES].to_numpy(dtype=float)


def profile_matrix():
    """Profiles A-E as a float array in the same feature order."""
    return np.array([[S.PROFILES[p][f] for f in S.FEATURE_NAMES] for p in "ABCDE"], dtype=float)
