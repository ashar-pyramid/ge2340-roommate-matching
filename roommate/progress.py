"""Per-step counts for the report: every pipeline step records rows in and out.

PLAN.md section 1 says every step writes its counts (rows in, rows out, reason)
to a log, so the report can quote exact numbers. The steps in `roommate/load.py`,
`roommate/scoring.py` and the three approaches call `record`; a command line run
prints the table and `roommate.evaluate` also saves it as results/<tag>/progress.csv.

The log is a simple in-memory list. Call `reset()` before a full pipeline run so a
long-lived interpreter (the demo app, tests) starts from a clean log.
"""

import csv
from pathlib import Path

_entries = []


def reset():
    """Forget everything recorded so far."""
    _entries.clear()


def record(step, **counts):
    """Add one step to the log. The step name and the counts are free-form."""
    _entries.append({"step": step, **counts})


def entries():
    """A copy of the log, as a list of dicts."""
    return [dict(e) for e in _entries]


def format_table():
    """Human-readable table, formatted like roommate.clean.format_log()."""
    if not _entries:
        return "(no pipeline steps recorded)"
    columns = []
    for e in _entries:
        for key in e:
            if key not in columns:
                columns.append(key)
    widths = {c: max(len(c), *(len(str(e.get(c, ""))) for e in _entries)) for c in columns}
    lines = ["  ".join(c.ljust(widths[c]) for c in columns), "-" * (sum(widths.values()) + 2 * (len(columns) - 1))]
    for e in _entries:
        lines.append("  ".join(str(e.get(c, "")).ljust(widths[c]) for c in columns))
    return "\n".join(lines)


def write_csv(path):
    """Save the log as CSV at `path` (parent folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = []
    for e in _entries:
        for key in e:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_entries)
    return path
