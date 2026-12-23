"""Review mode: one review in progress (REVIEW_SPEC.md), no Qt.

Holds the table with each row's flag, comment, moved time, reviewed
bounds and recorded Ozen values; resolves each row's audio and TextGrid on
disk; writes the sidecar ``<stem>.review.<ext>`` and, for recordings whose
tiers were edited, ``<TextGrid stem>.review.TextGrid`` (REVIEW_SPEC §10), or
``<stem>.review.mzd`` for a .mzd document (§12).
The Qt side is ``ozen/ui/review_panel.py``.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from . import boundaries as rb
from . import table as rt

AUDIO_EXTENSIONS = ('.wav', '.flac', '.ogg', '.mp3', '.aif', '.aiff')
#: Largest folder walk for the "Add folder" pool.
MAX_POOL_FILES = 50000
#: How deep the table's own folder is searched (0 = just the folder).
TABLE_DIR_DEPTH = 3
#: ... and for how long at most (a table saved in ~ shouldn't stall the UI).
TABLE_DIR_BUDGET_S = 1.0


class ReviewError(ValueError):
    """A table that can't be reviewed, with a message for the user."""


@dataclass
class RowFiles:
    audio: Optional[str] = None       # None: the table has no audio column
    textgrid: Optional[str] = None
    error: str = ''


def textgrid_sidecar(audio: Optional[str], textgrid: Optional[str], mzd: bool = False) -> Optional[Path]:
    """Where a recording's edited tiers are written (REVIEW_SPEC §10, §12):
    ``<TextGrid stem>.review.TextGrid`` next to its TextGrid, or next to the
    audio (``<audio stem>.review.TextGrid``) when it had none.  Never the input.
    An edited .mzd document (one it came from, or ``mzd``: the editor has one
    open) stays a document: ``<stem>.review.mzd``.
    """
    src = textgrid or audio
    if not src:
        return None
    p = Path(src)
    if p.name.lower().endswith('.mzd.gz'):
        p = p.with_suffix('')
    if mzd or p.suffix.lower() == '.mzd':
        return p.with_name(f'{p.stem}.review.mzd')
    return p.with_name(f'{p.stem}.review.TextGrid')


def output_path_for(table_path: str) -> Path:
    """Where the review is written: the sidecar, or the file itself when it is one."""
    p = Path(table_path)
    if p.stem.lower().endswith('.review'):
        return p
    return rt.sidecar_path(table_path)


def _detect(headers: list[str]) -> rt.Roles:
    """``detect_roles`` that also works without a time column (then has no time role)."""
    try:
        return rt.detect_roles(headers)
    except ValueError:
        # Detect the rest by giving it a time column, then drop that
        r = rt.detect_roles(headers + ['time'])
        r.roles = {k: v for k, v in r.roles.items() if v < len(headers)}
        return r


def detected_roles(headers: list[str]) -> dict[str, int]:
    """The roles detection finds, even when there is no time column (dialog defaults)."""
    return dict(_detect(headers).roles)


def roles_with(headers: list[str], chosen: dict[str, Optional[int]]) -> rt.Roles:
    """Detected roles with the user's choices applied (``None`` = no column).

    Raises ``ReviewError`` when there is still no time / start+end.
    """
    r = _detect(headers)
    keys = [rt.header_key(h) for h in headers]
    reserved = {i for i, k in enumerate(keys)
                if k.startswith('review_') or k.startswith(rt.OUTPUT['measure_prefix'])}
    roles = dict(r.roles)
    for role, col in chosen.items():
        roles.pop(role, None)
        if col is not None:
            for other, c in list(roles.items()):
                if c == col:
                    del roles[other]
            roles[role] = col
    if 'time' not in roles and ('start' not in roles or 'end' not in roles):
        raise ReviewError('The table needs a time column, or start and end columns')
    taken = set(roles.values())
    values = [i for i in range(len(headers)) if i not in taken and i not in reserved]
    return rt.Roles(roles, values, r.review, r.measures)


def visible_order(session: 'ReviewSession', flag: Optional[str], search: str,
                  sort_col: Optional[int], descending: bool) -> list[int]:
    """Row indices shown: filtered by flag (None = all) and search, then sorted.

    A column sorts numerically when at least half its filled cells are
    numbers; the rest (NA, --undefined--) go last.
    """
    needle = search.strip().lower()
    idx = [i for i, row in enumerate(session.rows)
           if (flag is None
               or (row.tags.count(flag[4:]) > 0 if flag.startswith('tag:') else row.flag == flag))
           and (not needle
                or any(needle in c.lower() for c in session.table.rows[i])
                or needle in row.comment.lower())]
    if sort_col is None:
        return idx
    cells = [r[sort_col] for r in session.table.rows]
    filled = [i for i in idx if cells[i].strip()]
    numeric = bool(filled) and 2 * sum(rt.parse_number(cells[i]) is not None for i in filled) >= len(filled)
    if numeric:
        nums = {i: rt.parse_number(cells[i]) for i in idx}
        have = sorted((i for i in idx if nums[i] is not None),
                      key=lambda i: -nums[i] if descending else nums[i])
        return have + [i for i in idx if nums[i] is None]
    # sorted() is stable with reverse=True too: ties stay in row order
    return sorted(idx, key=lambda i: cells[i].lower(), reverse=descending)


def folder_files(folder: str, max_depth: Optional[int] = None,
                 budget_s: Optional[float] = None) -> list[str]:
    """A folder's audio and annotation (TextGrid, .mzd) files (recursively, or ``max_depth`` levels).

    ``budget_s`` stops the walk after that many seconds (keeping what it found).
    """
    found: list[str] = []
    top = len(Path(folder).parts)
    deadline = None if budget_s is None else time.monotonic() + budget_s
    for root, dirs, files in os.walk(folder):
        if deadline is not None and time.monotonic() > deadline:
            break
        depth = len(Path(root).parts) - top
        dirs[:] = [] if max_depth is not None and depth >= max_depth else \
            [d for d in dirs if not d.startswith('.')]
        for f in files:
            low = f.lower()
            if low.endswith(AUDIO_EXTENSIONS) or low.endswith(('.textgrid', '.mzd')):
                found.append(Path(root, f).as_posix())
                if len(found) >= MAX_POOL_FILES:
                    return found
    return found


def table_in_folder(folder: str) -> rt.TablePick:
    """The review table at the top of ``folder`` (REVIEW_SPEC §8); paths are absolute.

    Raises ``ReviewError`` when there is none.
    """
    try:
        names = [e.name for e in os.scandir(folder) if e.is_file()]
    except OSError as e:
        raise ReviewError(f"Could not read the folder:\n{e}") from e
    try:
        pick = rt.pick_table(names)
    except ValueError:
        raise ReviewError(f'There is no table (.csv or .tsv) at the top of {Path(folder).name}.') from None
    full = lambda n: str(Path(folder, n))
    return rt.TablePick(pick.table and full(pick.table), [full(n) for n in pick.choose])


class ReviewSession:
    """A loaded table and its review state."""

    def __init__(self, path: str, text: Optional[str] = None,
                 registry_columns: Iterable[str] = (),
                 roles: Optional[dict[str, Optional[int]]] = None,
                 pool: Optional[list[str]] = None):
        self.path = str(path)
        self.name = Path(path).name
        self.base = str(Path(path).resolve().parent)
        if text is None:
            text = Path(path).read_text(encoding='utf-8-sig')
        try:
            self.table = rt.parse_table(text, self.name)
        except ValueError as e:
            if str(e) == 'unterminated_quote':
                raise ReviewError('The table has a quote (") that is never closed, '
                                  "so its rows can't be read") from e
            raise ReviewError(str(e)) from e
        self.registry_columns = list(registry_columns)
        self.set_roles(roles or {})
        self.output_path = output_path_for(self.path)
        #: Candidate files (absolute paths) matched by name when a cell's path
        #: doesn't exist as written: the table's own folder (a few levels
        #: down, so paths from another machine still resolve), plus "Add folder".
        #: Given = an earlier session's pool (no second walk).
        self.pool: list[str] = []
        if pool is not None:
            self.pool = list(pool)
        else:
            self.add_folder(self.base, max_depth=TABLE_DIR_DEPTH, budget_s=TABLE_DIR_BUDGET_S)
        #: Whether this session has written ``output_path``.
        self.saved = False
        #: Recordings (row file keys, ``(audio, textgrid)`` or ``'open'``)
        #: whose edited tiers were written, and where.
        self.edits: dict = {}
        #: Resuming a review: a recording's ``.review.TextGrid`` found on disk
        #: is its edited tiers (else only those written by this session are).
        self.resume_edits = False
        self._row_keys: dict[int, object] = {}

    def set_roles(self, chosen: dict[str, Optional[int]]) -> None:
        """(Re)assign column roles; resets the rows' review state from the table."""
        self.chosen_roles = dict(chosen)
        self.roles = roles_with(self.table.headers, chosen)
        self.rows = [rt.read_row(cells, self.roles) for cells in self.table.rows]
        self.measures: list[Optional[dict[str, str]]] = [r.measures for r in self.rows]
        self.time_touched: set[int] = set()
        #: Each row's reviewed interval (moved here, or read from
        #: review_start / review_end), and the rows moved here (written).
        self.bounds: list[Optional[tuple[float, float]]] = [r.review_bounds for r in self.rows]
        self.bounds_touched: set[int] = set()
        self._row_keys = {}
        self.pairs = rt.pair_columns(self.table.headers, self.roles.values, self.registry_columns)

    # ── Files ────────────────────────────────────────────────────────────

    @property
    def has_audio_column(self) -> bool:
        return 'audio' in self.roles.roles

    def add_folder(self, folder: str, max_depth: Optional[int] = None,
                   budget_s: Optional[float] = None) -> int:
        """Add a folder's audio and TextGrid files to the pool (see ``folder_files``)."""
        known = set(self.pool)
        self._row_keys = {}
        new = [p for p in folder_files(folder, max_depth, budget_s) if p not in known]
        self.pool.extend(new)
        return len(new)

    @property
    def has_tier_column(self) -> bool:
        return 'tier' in self.roles.roles

    def row_key(self, i: int):
        """Row i's recording, as ``(audio, textgrid)`` (``'open'`` without an
        audio column), or None when its files don't resolve.  Cached.
        """
        if not self.has_audio_column:
            return 'open'
        if i not in self._row_keys:
            f = self.files_for_row(i)
            self._row_keys[i] = None if f.error or f.audio is None else (f.audio, f.textgrid)
        return self._row_keys[i]

    def _resolve(self, cell: str) -> rt.Resolution:
        return rt.resolve_ref(cell, base=self.base, pool=self.pool, exists=os.path.isfile)

    @staticmethod
    def _describe(res: rt.Resolution, cell: str) -> str:
        if res.status == 'empty':
            return 'the file cell is empty'
        if res.status == 'missing':
            return f'"{cell}" was not found (next to the table, or in an added folder)'
        if res.status == 'ambiguous':
            return f'"{cell}" matches several files: ' + ', '.join(res.candidates)
        if res.status == 'url':
            return f'"{cell}" is a web address; desktop Ozen opens files on disk only'
        return ''

    def files_for_row(self, i: int) -> RowFiles:
        """Row i's audio and TextGrid on disk, or why not."""
        roles = self.roles.roles
        if 'audio' not in roles:
            return RowFiles()
        cells = self.table.rows[i]
        cell = cells[roles['audio']]
        audio = self._resolve(cell)
        if audio.status not in ('file', 'pool'):
            return RowFiles(error=self._describe(audio, cell.strip()))
        tg_cell = cells[roles['textgrid']] if 'textgrid' in roles else ''
        if tg_cell.strip():
            tg = self._resolve(tg_cell)
            if tg.status not in ('file', 'pool'):
                return RowFiles(audio.path, error='TextGrid: ' + self._describe(tg, tg_cell.strip()))
            return RowFiles(audio.path, tg.path)
        textgrid = rt.companion_textgrid_on_disk(audio.path)
        if textgrid is None and self.pool:
            textgrid = rt.companion_textgrid(audio.path, self.pool)
        return RowFiles(audio.path, textgrid)

    # ── Review state ─────────────────────────────────────────────────────

    def toggle_flag(self, i: int, flag: str) -> None:
        self.rows[i].flag = '' if self.rows[i].flag == flag else flag

    def set_comment(self, i: int, comment: str) -> None:
        self.rows[i].comment = comment

    def set_review_time(self, i: int, t: Optional[float]) -> None:
        """Move row i's measurement time (None = the row's own); drops its record."""
        self.rows[i].review_time = t
        self.time_touched.add(i)
        self.measures[i] = None

    # ── Boundaries (REVIEW_SPEC §10) ────────────────────────────────────

    def row_bounds(self, i: int) -> Optional[tuple[float, float]]:
        """Row i's current interval: its reviewed bounds, else its start / end."""
        row = self.rows[i]
        if self.bounds[i] is not None:
            return self.bounds[i]
        if row.start is not None and row.end is not None:
            return (row.start, row.end)
        return None

    def row_interval(self, i: int, tiers: list) -> Optional[rb.BoundaryRef]:
        """Row i's interval among ``tiers`` (``BTier``), or None (no tier, not found)."""
        row = self.rows[i]
        b = self.row_bounds(i)
        if not row.valid or not row.tier or b is None:
            return None
        return rb.find_interval(tiers, row.tier, b[0], b[1])

    def follow_move(self, moved: list[str], frm: float, to: float, tiers: list,
                    key) -> list[int]:
        """Boundaries moved ``frm`` -> ``to`` on the tiers named ``moved`` of
        recording ``key``: every row of it on one of those tiers with an end
        within tolerance of ``frm`` follows.  Returns the rows that moved.
        """
        changed = []
        for i, row in enumerate(self.rows):
            if not row.tier or not row.valid:
                continue
            cur = self.row_bounds(i)
            if cur is None:
                continue
            t = rb.find_tier(tiers, row.tier)
            if t == -1:
                continue
            nxt = rb.follow_move(cur, tiers[t].name, moved, frm, to)
            if nxt is None or self.row_key(i) != key:
                continue
            self.bounds[i] = nxt
            self.bounds_touched.add(i)
            changed.append(i)
        return changed

    @property
    def moved(self) -> int:
        return len(self.bounds_touched)

    def edited_textgrid_for(self, key, sidecar: Optional[Path]) -> Optional[Path]:
        """The edited tiers to open recording ``key`` with, or None (open its own)."""
        if key in self.edits:
            return self.edits[key]
        if self.resume_edits and sidecar is not None and sidecar.is_file():
            self.edits[key] = sidecar
            return sidecar
        return None

    @staticmethod
    def measurement_time(row: rt.ReviewRow) -> Optional[float]:
        """Where a row is measured: its moved time, else its own (REVIEW_SPEC §6)."""
        if row.review_time is not None:
            return row.review_time
        return row.time if row.time is not None else row.start

    @property
    def flagged(self) -> int:
        return sum(1 for r in self.rows if r.flag)

    @property
    def measured(self) -> int:
        return sum(1 for m in self.measures if m)

    # ── Output ───────────────────────────────────────────────────────────

    def measure_columns(self, registry_order: list[str]) -> list[str]:
        """The ``ozen_*`` names written: ``time``, then registry order, then the rest."""
        present: set[str] = set()
        for m in self.measures:
            if m:
                present.update(m)
        if not present:
            return []
        order = [c for col in registry_order for c in (col, f'{col}_smooth')]
        rest = sorted(c for c in present if c != 'time' and c not in order)
        return ['time', *(c for c in order if c in present), *rest]

    def output_text(self, registry_order: list[str]) -> str:
        reviews = []
        for i, r in enumerate(self.rows):
            rv: dict = {'flag': r.flag, 'comment': r.comment}
            if i in self.time_touched:
                rv['time'] = r.review_time
            if self.measures[i]:
                rv['measures'] = self.measures[i]
            if i in self.bounds_touched:
                rv['bounds'] = self.bounds[i]
            reviews.append(rv)
        return rt.write_table(self.table, reviews, self.measure_columns(registry_order))

    def save(self, registry_order: list[str]) -> Path:
        """Write the review to ``output_path`` (via a temp file, so a crash can't truncate it)."""
        out = self.output_path
        tmp = out.with_name(out.name + '.tmp')
        tmp.write_text(self.output_text(registry_order), encoding='utf-8', newline='')
        os.replace(tmp, out)
        self.saved = True
        return out


def label_of(session: ReviewSession, i: int) -> str:
    col = session.roles.roles.get('label')
    return session.table.rows[i][col] if col is not None else ''


def short_name(cell: str) -> str:
    return re.split(r'[\\/]', cell.strip())[-1]
