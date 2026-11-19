"""Data cleaning with a log of what was removed and why (for the report).

Rules are fixed before looking at real data; see survey/questions.md.

Free text gets anonymised here (the survey asks people not to write their name,
ID or contact details, and the consent text promises anonymity). The redaction is
deliberately conservative: obvious emails, links, phone numbers, student IDs,
handles and names after cue phrases are replaced with a bracketed placeholder.
It cannot catch every possible name; the group still reads the real texts once
before analysis and can extend `PII_PATTERNS` / `NAME_PATTERNS` if needed.
"""

import re

from . import progress, schema as S

# Things that are unambiguously personal data. Order matters: emails and links
# are replaced before the number patterns get a chance at them.
PII_PATTERNS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("link", re.compile(r"https?://\S+|www\.\S+")),
    ("id", re.compile(r"(?i)\b(?:student\s*)?id\s*(?:number|no\.?)?\s*[:：]?\s*\d{6,10}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?852[\s.-]?)?[2-9]\d{3}[\s.-]?\d{4}(?!\d)")),
    ("id", re.compile(r"(?<!\d)\d{7,10}(?!\d)")),
    ("handle", re.compile(r"(?<![\w.])@\w{2,}")),
]

# Names: an explicit cue ("my name is ...", "contact: ...") is trusted; the softer
# cues ("I am ...", "this is ...") only redact a capitalised name, so that normal
# sentences such as "I am fairly relaxed about tidiness" are left alone.
NAME_PATTERNS_EXPLICIT = [
    re.compile(r"\b(?:my name is|call me|name)\s*[:：]?\s*"
               r"([A-Za-z][\w'-]+(?:\s+[A-Za-z][\w'-]+){0,2})", re.IGNORECASE),
]
NAME_PATTERNS_SOFT = [
    re.compile(r"\b(?:i am|i'm|this is)\s+"
               r"([A-Za-z][\w'-]+(?:\s+[A-Za-z][\w'-]+){0,2})", re.IGNORECASE),
]

# Words that can follow "I am" but are not names. Without this list, sentences
# like "I am a tidy person" would lose the word "a".
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "so", "very", "quite", "really", "not",
    "also", "always", "usually", "often", "sometimes", "never", "still", "just",
    "from", "in", "at", "on", "with", "for", "of", "to", "about", "looking",
    "hoping", "studying", "going", "doing", "working", "living", "staying", "here",
    "new", "first", "second", "third", "year", "student", "male", "female", "boy",
    "girl", "chinese", "korean", "japanese", "indian", "asian", "local",
    "international", "exchange", "quiet", "tidy", "messy", "social", "shy",
    "friendly", "flexible", "easy", "easygoing", "calm", "relaxed", "busy",
    "fine", "okay", "ok", "good", "bad", "happy", "sure", "ready", "open",
}

PLACEHOLDERS = {
    "email": "[email]",
    "link": "[link]",
    "phone": "[phone]",
    "id": "[id]",
    "handle": "[handle]",
    "name": "[name]",
}


def _name_words(candidate, require_capitals):
    """The leading words of a capture that could be a person's name.

    Stops at the first word that is too short, is an ordinary word, or (for the
    softer cues) is not capitalised, so "I am John and I am tidy" keeps "John"
    and "I am fairly relaxed" keeps nothing.
    """
    kept = []
    for word in candidate.split():
        if len(word) < 2 or word.lower() in STOPWORDS:
            break
        if require_capitals and not word[0].isupper():
            break
        kept.append(word)
    return kept


def _redact_name(match, require_capitals):
    words = _name_words(match.group(1), require_capitals)
    if not words:
        return match.group(0)
    return match.group(0).replace(" ".join(words), PLACEHOLDERS["name"], 1)


def redact_pii(text):
    """Replace obvious personal data in one self-description with placeholders."""
    if not isinstance(text, str) or not text.strip():
        return text
    out = text
    for kind, pattern in PII_PATTERNS:
        out = pattern.sub(PLACEHOLDERS[kind], out)
    for pattern in NAME_PATTERNS_EXPLICIT:
        out = pattern.sub(lambda m: _redact_name(m, require_capitals=False), out)
    for pattern in NAME_PATTERNS_SOFT:
        out = pattern.sub(lambda m: _redact_name(m, require_capitals=True), out)
    return re.sub(r"\s+", " ", out).strip()


def redact_texts(values):
    """Redact a column of free text; returns (new_values, number_changed)."""
    redacted = [redact_pii(v) for v in values]
    changed = sum(1 for a, b in zip(values, redacted) if a != b)
    return redacted, changed


def clean(df):
    """Apply the cleaning rules to an encoded table.

    Returns (clean_df, log), where log is a list of (step, rows_removed, rows_left).
    "Prefer not to say" respondents are kept (their ratings still count) but
    marked poolable=False, because the same-gender rule cannot be applied to them.
    Free text is anonymised at the end of the cleaning steps.
    """
    log = [("Responses received", 0, len(df))]
    rows_in = len(df)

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

    # Privacy step: names, IDs and contact details never reach scoring or the repo.
    df["text"], changed = redact_texts(df["text"].tolist())
    log.append(("Free text anonymised", 0, len(df)))
    progress.record("clean", rows_in=rows_in, rows_out=len(df), removed=rows_in - len(df),
                    text_redacted=changed)

    return df.reset_index(drop=True), log


def format_log(log):
    lines = [f"{'Step':<32}{'Removed':>8}{'Left':>6}"]
    for name, removed, left in log:
        lines.append(f"{name:<32}{removed:>8}{left:>6}")
    return "\n".join(lines)
