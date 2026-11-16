"""Data cleaning with a log of what was removed and why (for the report).

Rules are fixed before looking at real data; see survey/questions.md.
"""

from . import schema as S


def clean(df):
    """Apply the cleaning rules to an encoded table.

    Returns (clean_df, log), where log is a list of (step, rows_removed, rows_left).
    "Prefer not to say" respondents are kept (their ratings still count) but
    marked poolable=False, because the same-gender rule cannot be applied to them.
    """
    log = [("Responses received", 0, len(df))]

    def step(name, keep_mask):
        nonlocal df
        removed = int((~keep_mask).sum())
        df = df[keep_mask]
        log.append((name, removed, len(df)))

    step("Did not consent", df["consent"] == S.CONSENT_YES)
    step("Failed attention check", df["attention"] == S.ATTENTION_PASS)
    step("Inconsistent tidiness answers", ~((df["tidiness"] >= 4) & (df["messy_ok"] >= 4)))
    answer_cols = [c for c in df.columns if c != "student_id"]
    step("Duplicate submission", ~df.duplicated(subset=answer_cols, keep="first"))
    required = S.FEATURE_NAMES + ["s"]
    step("Missing or unreadable answers", df[required].notna().all(axis=1))

    df = df.copy()
    df["poolable"] = df["gender"].isin(S.GENDERS_POOLABLE)
    return df.reset_index(drop=True), log


def format_log(log):
    lines = [f"{'Step':<32}{'Removed':>8}{'Left':>6}"]
    for name, removed, left in log:
        lines.append(f"{name:<32}{removed:>8}{left:>6}")
    return "\n".join(lines)
