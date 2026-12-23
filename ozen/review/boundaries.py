"""Boundaries across tiers (REVIEW_SPEC §10), shared with ozen-web's
``src/lib/review/boundaries.ts`` -- ``review_cases.json`` ``boundaries``
tests both.

A boundary is named by its tier and index (``BoundaryRef``): on an interval
tier, index k (1 <= k < n) is the boundary between intervals k-1 and k, at
``intervals[k].start``; the tier's outer edges are not boundaries.  On a
point tier, index k is the point itself (``intervals[k].start``).

Tiers here are ``BTier``: a name, a type ('interval' / 'point') and
``(start, end, text)`` intervals.  ``tiers_of`` makes them from Ozen's
``AnnotationSet`` (interval tiers only: Ozen reads no point tiers), and
desktop boundary k is ``Tier.boundaries[k - 1]``.  Pure functions; tiers
are never modified in place.  No Qt.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

_SPEC = json.loads(Path(__file__).with_name('review.json').read_text(encoding='utf-8'))

TOLERANCE_S: float = _SPEC['boundaries']['tolerance_s']


class BoundaryRef(NamedTuple):
    tier: int
    index: int


@dataclass(frozen=True)
class BTier:
    name: str
    type: str                                   # 'interval' | 'point'
    intervals: tuple[tuple[float, float, str], ...]


def tiers_of(annotations) -> list[BTier]:
    """An ``AnnotationSet``'s tiers as ``BTier`` (all interval tiers)."""
    if annotations is None:
        return []
    out = []
    for t in annotations.get_tiers():
        times = t.get_all_times()
        out.append(BTier(t.name, 'interval', tuple(
            (times[k], times[k + 1], t.get_interval_text(k)) for k in range(t.num_intervals))))
    return out


def find_tier(tiers: Sequence[BTier], name: str) -> int:
    """A tier by name: the first with exactly that name, else the only one equal ignoring case; -1 if none."""
    want = name.strip()
    for i, t in enumerate(tiers):
        if t.name == want:
            return i
    lower = [i for i, t in enumerate(tiers) if t.name.lower() == want.lower()]
    return lower[0] if len(lower) == 1 else -1


def find_interval(tiers: Sequence[BTier], name: str, start: float, end: float,
                  tol: float = TOLERANCE_S) -> Optional[BoundaryRef]:
    """The interval of tier ``name`` (an interval tier) whose start and end are
    both within ``tol`` of ``start`` / ``end``; among several, the closest
    (largest of the two differences, then the first).  None when there is none.
    ``index`` is then the interval's index.
    """
    t = find_tier(tiers, name)
    if t == -1 or tiers[t].type != 'interval':
        return None
    best, best_err = None, math.inf
    for k, (s, e, _) in enumerate(tiers[t].intervals):
        err = max(abs(s - start), abs(e - end))
        if err <= tol and err < best_err:
            best, best_err = BoundaryRef(t, k), err
    return best


def is_boundary(tiers: Sequence[BTier], b: BoundaryRef) -> bool:
    if not 0 <= b.tier < len(tiers):
        return False
    tier = tiers[b.tier]
    n = len(tier.intervals)
    return 1 <= b.index < n if tier.type == 'interval' else 0 <= b.index < n


def boundary_time(tiers: Sequence[BTier], b: BoundaryRef) -> float:
    return tiers[b.tier].intervals[b.index][0]


def linked_boundaries(tiers: Sequence[BTier], b: BoundaryRef,
                      tol: float = TOLERANCE_S) -> list[BoundaryRef]:
    """``b`` and the boundaries of the other tiers within ``tol`` of it (at most
    one per tier: the closest), ``b`` first, then in tier order.  [] when ``b``
    is not a boundary.
    """
    b = BoundaryRef(*b)
    if not is_boundary(tiers, b):
        return []
    t = boundary_time(tiers, b)
    out = [b]
    for ti, tier in enumerate(tiers):
        if ti == b.tier:
            continue
        best, best_err = -1, math.inf
        for k in range(len(tier.intervals)):
            ref = BoundaryRef(ti, k)
            if not is_boundary(tiers, ref):
                continue
            err = abs(boundary_time(tiers, ref) - t)
            if err <= tol and err < best_err:
                best, best_err = k, err
        if best != -1:
            out.append(BoundaryRef(ti, best))
    return out


def move_allowed(tiers: Sequence[BTier], refs: Sequence[BoundaryRef], t: float) -> bool:
    """Whether every boundary of ``refs`` can move to ``t``: never reaching or
    passing a neighbouring boundary, or an outer edge, of any of their tiers.
    """
    if not refs or not math.isfinite(t):
        return False
    for b in refs:
        b = BoundaryRef(*b)
        if not is_boundary(tiers, b):
            return False
        iv = tiers[b.tier].intervals
        if tiers[b.tier].type == 'interval':
            if t <= iv[b.index - 1][0] or t >= iv[b.index][1]:
                return False
        else:
            if b.index > 0 and t <= iv[b.index - 1][0]:
                return False
            if b.index < len(iv) - 1 and t >= iv[b.index + 1][0]:
                return False
    return True


def move_boundaries(tiers: Sequence[BTier], refs: Sequence[BoundaryRef],
                    t: float) -> Optional[list[BTier]]:
    """New tiers with every boundary of ``refs`` at time ``t``, or None when
    refused (``move_allowed``) -- intervals never shrink to nothing or swap order.
    """
    if not move_allowed(tiers, refs, t):
        return None
    out = list(tiers)
    for b in refs:
        b = BoundaryRef(*b)
        tier = out[b.tier]
        iv = list(tier.intervals)
        if tier.type == 'interval':
            s, _, text = iv[b.index - 1]
            iv[b.index - 1] = (s, t, text)
            _, e, text = iv[b.index]
            iv[b.index] = (t, e, text)
        else:
            iv[b.index] = (t, t, iv[b.index][2])
        out[b.tier] = replace(tier, intervals=tuple(iv))
    return out


def follow_move(row: tuple[float, float], tier: str, moved: Sequence[str],
                frm: float, to: float, tol: float = TOLERANCE_S) -> Optional[tuple[float, float]]:
    """A reviewed interval ``(start, end)`` after a move ``frm`` -> ``to`` on the
    tiers named in ``moved``: an end of ``row`` (on tier ``tier``) within ``tol``
    of ``frm`` follows; None when neither does.
    """
    if tier not in moved:
        return None
    start = to if abs(row[0] - frm) <= tol else row[0]
    end = to if abs(row[1] - frm) <= tol else row[1]
    return None if (start, end) == tuple(row) else (start, end)
