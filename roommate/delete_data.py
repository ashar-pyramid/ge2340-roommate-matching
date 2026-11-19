"""Delete the real (non-fake) survey data after the course, as the consent text promises.

Usage:
    python -m roommate.delete_data          # dry run: show what would be deleted
    python -m roommate.delete_data --yes    # actually delete it

Only the four fixed folders below are ever removed, and only inside the project
folder. Fake practice data is left alone. See docs/DATA_DELETION.md.
"""

import argparse
import shutil
from pathlib import Path

TARGETS = [
    Path("data") / "raw",
    Path("data") / "clean",
    Path("results") / "real",
    Path("figures") / "real",
]


def _inside(root, path):
    """True only if `path` is strictly inside `root` (never root itself)."""
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return path.resolve() != root.resolve()


def delete_targets(root=".", dry_run=True):
    """Delete the TARGETS under `root`; returns a list of (action, path) pairs."""
    root = Path(root)
    actions = []
    for relative in TARGETS:
        path = root / relative
        if not path.exists():
            actions.append(("absent", str(path)))
            continue
        if not _inside(root, path):
            actions.append(("skipped (outside the project folder)", str(path)))
            continue
        if dry_run:
            actions.append(("would delete", str(path)))
        else:
            shutil.rmtree(path)
            actions.append(("deleted", str(path)))
    return actions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yes", action="store_true", help="actually delete (default is a dry run)")
    ap.add_argument("--root", default=".", help="project folder (for tests; default: current folder)")
    args = ap.parse_args(argv)

    actions = delete_targets(args.root, dry_run=not args.yes)
    for action, path in actions:
        print(f"{action:<40} {path}")
    if not args.yes:
        print("\nDry run only. Re-run with --yes to delete the real data.")
    else:
        print("\nDone. Also delete the Google Sheet, the form responses tab and any stray copies;"
              " see docs/DATA_DELETION.md for the full checklist.")
    return actions


if __name__ == "__main__":
    main()
