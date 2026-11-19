"""Shared matching pieces: the result type, greedy pairing, and running per gender."""

from dataclasses import dataclass, field

import numpy as np

GENDER_ALIASES = {
    "male": "Male", "m": "Male",
    "female": "Female", "f": "Female",
}


def parse_single_rooms(spec):
    """Parse a command line spec into the dict the matching functions take.

    The spec is a comma separated list of gender=count, for example
    "Male=3,Female=2" or "m=3,f=2". An empty spec means no single rooms.
    Unknown genders and negative counts raise ValueError (argparse shows the message).
    """
    if not spec:
        return {}
    out = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"expected gender=count, got {part!r}")
        gender, _, count = part.partition("=")
        key = GENDER_ALIASES.get(gender.strip().lower())
        if key is None:
            raise ValueError(f"unknown gender {gender.strip()!r}; use Male or Female")
        try:
            n = int(count)
        except ValueError:
            raise ValueError(f"count for {key} must be a whole number, got {count.strip()!r}") from None
        if n < 0:
            raise ValueError(f"count for {key} must not be negative")
        out[key] = out.get(key, 0) + n
    return out


@dataclass
class Matching:
    """Students are referred to by row position in the cohort table."""
    pairs: list = field(default_factory=list)    # list of (i, j)
    singles: list = field(default_factory=list)  # list of i
    info: dict = field(default_factory=dict)     # method-specific notes, e.g. leftovers in B

    def merge(self, other):
        info = dict(self.info)
        for k, v in other.info.items():
            info[k] = info.get(k, 0) + v if isinstance(v, (int, float)) else v
        return Matching(self.pairs + other.pairs, self.singles + other.singles, info)


def drop_worst_pairs(matching, W, n_pairs):
    """Turn the lowest-scoring pairs into single rooms until only n_pairs pairs remain."""
    if len(matching.pairs) <= n_pairs:
        return matching
    ranked = sorted(matching.pairs, key=lambda p: -W[p])
    kept, dropped = ranked[:n_pairs], ranked[n_pairs:]
    singles = list(matching.singles) + [i for p in dropped for i in p]
    return Matching(kept, sorted(singles), dict(matching.info))


def n_pairs_for(n_students, n_single_rooms):
    """How many double rooms get filled: everyone not in a single room is paired.

    With an odd number left over, one extra student goes to a single room.
    """
    singles = min(n_single_rooms, n_students)
    return (n_students - singles) // 2


def greedy_pairs(members, W, n_pairs):
    """Pick the best remaining pair again and again until n_pairs pairs are chosen.

    members: list of student positions; W: full score matrix indexed by position.
    Returns a Matching for these members only.
    """
    members = list(members)
    cand = []
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            i, j = members[a], members[b]
            cand.append((W[i, j], i, j))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))  # ties broken by position, so results repeat
    free = set(members)
    pairs = []
    for _, i, j in cand:
        if len(pairs) == n_pairs:
            break
        if i in free and j in free:
            pairs.append((i, j))
            free -= {i, j}
    return Matching(pairs, sorted(free))


def by_gender(cohort, match_fn, single_rooms=None):
    """Run a matching function separately for each gender pool and combine the results.

    cohort: cleaned table with 'gender' and 'poolable' columns.
    match_fn(members, n_single_rooms) -> Matching.
    single_rooms: dict gender -> number of single rooms (default 0 for each).
    Students who are not poolable are left out of the result.
    """
    single_rooms = single_rooms or {}
    result = Matching()
    pool = cohort[cohort["poolable"]]
    for gender, group in pool.groupby("gender", sort=True):
        members = list(group.index)
        result = result.merge(match_fn(members, single_rooms.get(gender, 0)))
    return result


def check_valid(matching, cohort):
    """Raise if anyone is placed twice or a pair mixes genders."""
    placed = [i for p in matching.pairs for i in p] + list(matching.singles)
    if len(placed) != len(set(placed)):
        raise AssertionError("A student was placed more than once.")
    g = cohort["gender"].to_numpy()
    for i, j in matching.pairs:
        if g[i] != g[j]:
            raise AssertionError(f"Mixed-gender pair: {i}, {j}")
    expected = set(np.flatnonzero(cohort["poolable"].to_numpy()))
    if set(placed) != expected:
        raise AssertionError("Not every poolable student was placed.")
