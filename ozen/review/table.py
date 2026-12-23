"""Review mode: the results table and its rules.

Follows ``REVIEW_SPEC.md`` beside this module, shared with ozen-web
(``src/lib/review/table.ts``); ``review_cases.json`` is the test vectors
both run.  Pure functions, no Qt.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import quote, unquote, urljoin, urlsplit

_SPEC = json.loads(Path(__file__).with_name('review.json').read_text(encoding='utf-8'))

FLAGS: list[dict] = _SPEC['flags']
KEYS: dict = _SPEC['keys']
VIEW: dict = _SPEC['view']
OUTPUT: dict = _SPEC['output']
BOUNDARIES: dict = _SPEC['boundaries']
_FLAG_VALUES = {f['value'] for f in FLAGS}


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    delimiter: str
    comments: list[str] = field(default_factory=list)   # '#' lines before the header (§1)


@dataclass
class Roles:
    roles: dict[str, int]
    values: list[int]               # neither a role nor a review_* / ozen_* column
    review: dict[str, int] = field(default_factory=dict)   # 'flag' / 'comment' / 'time' / 'start' / 'end'
    measures: dict[str, int] = field(default_factory=dict)  # existing ozen_<name> columns by name


@dataclass
class ReviewRow:
    time: Optional[float]
    start: Optional[float]
    end: Optional[float]
    valid: bool
    flag: str = ''
    comment: str = ''
    review_time: Optional[float] = None   # a moved measurement time
    measures: Optional[dict[str, str]] = None   # read back from ozen_* (when ozen_time is set)
    tier: str = ''                        # the row's tier (``tier`` column, trimmed; REVIEW_SPEC §10)
    review_bounds: Optional[tuple[float, float]] = None   # review_start / review_end (both set), or None
    tags: list[str] = field(default_factory=list)   # the pipeline's marks (flags / tags column, §3 v3)


@dataclass
class Resolution:
    status: str                     # url | file | pool | ambiguous | missing | empty
    path: Optional[str] = None
    candidates: list[str] = field(default_factory=list)


@dataclass
class RowView:
    window: tuple[float, float]
    cursor: float
    selection: Optional[tuple[float, float]]


# ── Reading ──────────────────────────────────────────────────────────────

def split_comments(text: str) -> tuple[list[str], str]:
    """The '#' lines (and blank lines) before the header, and the text from the header on (§1)."""
    comments: list[str] = []
    pos = 0
    while pos < len(text):
        nl = text.find('\n', pos)
        end = len(text) if nl == -1 else nl
        line = text[pos:end]
        if line.endswith('\r'):
            line = line[:-1]
        if line.startswith('#'):
            comments.append(line)
        elif not re.fullmatch(r'[ \t]*', line):
            break
        pos = len(text) if nl == -1 else nl + 1
    return comments, text[pos:]


def parse_table(text: str, name: Optional[str] = None) -> Table:
    """Parse CSV/TSV/semicolon text (REVIEW_SPEC §1).

    ``name`` (the file name) only picks the delimiter of a one-column table.
    Raises ``ValueError('unterminated_quote')``.
    """
    if text.startswith('\ufeff'):
        text = text[1:]
    comments, text = split_comments(text)
    delimiter = _detect_delimiter(text)
    if delimiter is None:
        delimiter = ',' if re.search(r'\.csv$', name or '', re.IGNORECASE) else '\t'
    records = [r for r in _split_records(text, delimiter)
               if any(q or v.strip() for v, q in r)]
    if not records:
        raise ValueError('The table is empty')
    headers = [v.strip() for v, _ in records[0]]
    data = records[1:]
    if not data:
        raise ValueError('The table has a header but no rows')
    # R's write.table: row names, and a header one cell short
    if (all(len(r) == len(headers) + 1 for r in data)
            and any(r[-1][1] or r[-1][0].strip() for r in data)):
        headers.insert(0, '')
    rows = []
    for rec in data:
        cells = [v if quoted else v.strip() for v, quoted in rec][:len(headers)]
        cells += [''] * (len(headers) - len(cells))
        rows.append(cells)
    return Table(headers, rows, delimiter, comments)


_DELIMITERS = ('\t', ',', ';')


def _detect_delimiter(text: str) -> Optional[str]:
    """The header line's delimiter, or None when it has none (a one-column table)."""
    counts = dict.fromkeys(_DELIMITERS, 0)
    in_quotes = False
    cell_start = blank = True
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    i += 1
                else:
                    in_quotes = False
        elif ch in '\r\n':
            if not blank:
                break
            counts = dict.fromkeys(_DELIMITERS, 0)
            cell_start = True
        elif ch in counts:
            counts[ch] += 1
            cell_start = True
        elif ch == '"' and cell_start:
            in_quotes = True
            blank = False
        elif ch != ' ':
            cell_start = blank = False
        i += 1
    best = '\t'
    for d in _DELIMITERS:
        if counts[d] > counts[best]:
            best = d
    return best if counts[best] > 0 else None


def _split_records(text: str, delimiter: str) -> list[list[tuple[str, bool]]]:
    """Records of (value, quoted) cells.

    A ``"`` opens a quoted section only at the start of a cell (after
    spaces); quoted sections may hold delimiters and newlines.
    """
    records: list[list[tuple[str, bool]]] = []
    record: list[tuple[str, bool]] = []
    value: list[str] = []
    quoted = in_quotes = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    value.append('"')
                    i += 1
                else:
                    in_quotes = False
            else:
                value.append(ch)
        elif ch == '"' and not quoted and not ''.join(value).strip():
            in_quotes = quoted = True
            value = []
        elif ch == delimiter:
            record.append((''.join(value), quoted))
            value, quoted = [], False
        elif ch in '\r\n':
            if ch == '\r' and i + 1 < n and text[i + 1] == '\n':
                i += 1
            record.append((''.join(value), quoted))
            records.append(record)
            record, value, quoted = [], [], False
        else:
            value.append(ch)
        i += 1
    if in_quotes:
        raise ValueError('unterminated_quote')
    if value or quoted or record:
        record.append((''.join(value), quoted))
        records.append(record)
    return records


# ── Roles ────────────────────────────────────────────────────────────────

def header_key(h: str) -> str:
    """Lowercased, trimmed, whitespace/-/. runs → _."""
    return re.sub(r'[\s.\-]+', '_', h.strip().lower())


def detect_roles(headers: list[str]) -> Roles:
    """Column roles (REVIEW_SPEC §2).  Raises ``ValueError('missing_time')``."""
    keys = [header_key(h) for h in headers]
    is_review = [k.startswith('review_') or k.startswith(OUTPUT['measure_prefix']) for k in keys]
    roles: dict[str, int] = {}
    taken: set[int] = set()
    for entry in _SPEC['roles']:
        for alias in entry['aliases']:
            idx = next((i for i, k in enumerate(keys)
                        if k == alias and i not in taken and not is_review[i]), None)
            if idx is not None:
                roles[entry['role']] = idx
                taken.add(idx)
                break
    if 'time' not in roles and ('start' not in roles or 'end' not in roles):
        raise ValueError('missing_time')
    review = {}
    for name in ('flag', 'comment', 'time', 'start', 'end'):
        if OUTPUT[name] in keys:
            review[name] = keys.index(OUTPUT[name])
    prefix = OUTPUT['measure_prefix']
    measures: dict[str, int] = {}
    for i, k in enumerate(keys):
        name = headers[i].strip()[len(prefix):]
        if k.startswith(prefix) and name and name not in measures:
            measures[name] = i
    values = [i for i in range(len(keys)) if i not in taken and not is_review[i]]
    return Roles(roles, values, review, measures)


# ── Rows ─────────────────────────────────────────────────────────────────

_NUMBER = re.compile(r'[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?')


def parse_number(cell: Optional[str]) -> Optional[float]:
    s = (cell or '').strip()
    if not _NUMBER.fullmatch(s):
        return None
    v = float(s)
    return v if math.isfinite(v) else None


def parse_flag(cell: Optional[str]) -> str:
    s = (cell or '').strip().lower()
    return s if s in _FLAG_VALUES else ''


def read_row(cells: list[str], r: Roles) -> ReviewRow:
    """One table row's times and review state (REVIEW_SPEC §3)."""
    def num(role):
        return parse_number(cells[r.roles[role]]) if role in r.roles else None

    time, start, end = num('time'), num('start'), num('end')
    if start is not None and end is not None:
        valid = end >= start
    else:
        valid = time is not None
    rs = parse_number(cells[r.review['start']]) if 'start' in r.review else None
    re_ = parse_number(cells[r.review['end']]) if 'end' in r.review else None
    return ReviewRow(
        time, start, end, valid,
        flag=parse_flag(cells[r.review['flag']]) if 'flag' in r.review else '',
        comment=cells[r.review['comment']] if 'comment' in r.review else '',
        review_time=parse_number(cells[r.review['time']]) if 'time' in r.review else None,
        measures=_read_measures(cells, r.measures),
        tier=cells[r.roles['tier']].strip() if 'tier' in r.roles else '',
        review_bounds=(rs, re_) if rs is not None and re_ is not None and re_ >= rs else None,
        tags=parse_tags(cells[r.roles['tags']]) if 'tags' in r.roles else [],
    )


def parse_tags(cell: Optional[str]) -> list[str]:
    """A tags cell: split on whitespace, ``,`` and ``;``, empty pieces dropped, each kept once (§3)."""
    out: list[str] = []
    for t in re.split(r'[\s,;]+', cell or ''):
        if t and t not in out:
            out.append(t)
    return out


def tag_counts(rows) -> list[tuple[str, int]]:
    """Every tag of ``rows``, by first appearance, with how many rows carry it."""
    counts: dict[str, int] = {}
    for r in rows:
        for t in r.tags:
            counts[t] = counts.get(t, 0) + 1
    return list(counts.items())


def _read_measures(cells: list[str], columns: dict[str, int]) -> Optional[dict[str, str]]:
    time_name = next((n for n in columns if header_key(n) == 'time'), None)
    if time_name is None or not cells[columns[time_name]].strip():
        return None
    return {('time' if header_key(n) == 'time' else n): cells[i] for n, i in columns.items()}


# ── Pairing ──────────────────────────────────────────────────────────────

def pair_columns(headers: list[str], values: list[int], registry: list[str]) -> dict[int, str]:
    """Value column → registry column (REVIEW_SPEC §4), registry in registry order."""
    aliases = _SPEC['pair_aliases']
    pairs: dict[int, str] = {}
    for reg in registry:
        accept = {header_key(reg), *aliases.get(reg, [])}
        col = next((i for i in values if i not in pairs and header_key(headers[i]) in accept), None)
        if col is not None:
            pairs[col] = reg
    return pairs


# ── Resolving files ──────────────────────────────────────────────────────

_URL = re.compile(r'https?://', re.IGNORECASE)


def _normalise(ref: str) -> str:
    """REVIEW_SPEC §5 step 2."""
    p = ref.replace('\\', '/')
    if re.match(r'file://', p, re.IGNORECASE):
        p = p[7:]
        if not p.startswith('/'):
            p = '//' + p                    # file://host/share/...
        if not re.search(r'%(?![0-9A-Fa-f]{2})', p):
            try:
                p = unquote(p, errors='strict')
            except UnicodeDecodeError:
                pass                        # not percent-encoded after all
        if re.match(r'/[A-Za-z]:/', p):
            p = p[1:]                       # file:///C:/...
    unc = p.startswith('//')
    p = re.sub(r'/{2,}', '/', p)
    p = '/'.join(s for i, s in enumerate(p.split('/')) if s != '.' and not (s == '' and i > 0))
    return '/' + p if unc else p


def _url_base(base: Optional[str]) -> Optional[str]:
    """A URL (with a host) to resolve against, or None."""
    if not base or not _URL.match(base):
        return None
    try:
        return base if urlsplit(base).netloc else None
    except ValueError:
        return None


def _encode_path(p: str) -> str:
    """Each segment percent-encoded (UTF-8, all but A-Z a-z 0-9 - . _ ~)."""
    return '/'.join(quote(s, safe='') for s in p.split('/'))


def _join_path(d: str, ref: str) -> Optional[str]:
    """``d/ref`` with ``..`` resolved, or None when ``..`` climbs out of it."""
    out: list[str] = []
    for s in _segments(d) + _segments(ref):
        if s == '..':
            if not out:
                return None
            out.pop()
        else:
            out.append(s)
    return '/'.join(out)


def _is_absolute(p: str) -> bool:
    return p.startswith('/') or re.match(r'[A-Za-z]:/', p) is not None


def _segments(p: str) -> list[str]:
    return [s for s in p.split('/') if s]


def _trailing_match(a: list[str], b: list[str]) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[-1 - n].lower() == b[-1 - n].lower():
        n += 1
    return n


def resolve_ref(ref: str, base: Optional[str] = None, pool: Optional[list[str]] = None,
                exists: Optional[Callable[[str], bool]] = None,
                pool_base: Optional[str] = None) -> Resolution:
    """Resolve a table cell to a file (REVIEW_SPEC §5).

    ``base`` is the table's directory or URL, ``exists`` the filesystem check
    (desktop always has one), ``pool`` extra candidate paths ('/'-separated),
    ``pool_base`` the table's own directory in the pool when it is one of them.
    """
    raw = ref.strip()
    if not raw:
        return Resolution('empty')
    if _URL.match(raw):
        return Resolution('url', raw)
    p = _normalise(raw)
    base_url = _url_base(base)
    if not _is_absolute(p) and base_url:
        return Resolution('url', urljoin(base_url, _encode_path(p)))
    if exists is not None:
        if _is_absolute(p):
            if exists(p):
                return Resolution('file', p)
        elif base and not _URL.match(base):
            joined = base.rstrip('/') + '/' + p
            if exists(joined):
                return Resolution('file', joined)
    if not _is_absolute(p) and pool_base is not None:
        target = _join_path(pool_base, p)
        hits = [c for c in pool or []
                if target is not None and '/'.join(_segments(c)).lower() == target.lower()]
        if len(hits) == 1:
            return Resolution('pool', hits[0])
    ref_segs = _segments(p)
    name = ref_segs[-1] if ref_segs else ''
    best, top = 0, []
    for cand in pool or []:
        cs = _segments(cand)
        if not cs or cs[-1].lower() != name.lower():
            continue
        score = _trailing_match(ref_segs, cs)
        if score > best:
            best, top = score, [cand]
        elif score == best:
            top.append(cand)
    if not top:
        return Resolution('missing')
    if len(top) > 1:
        exact = [c for c in top if _segments(c)[-1] == name]
        if len(exact) == 1:
            return Resolution('pool', exact[0])
        return Resolution('ambiguous', candidates=top)
    return Resolution('pool', top[0])


#: The extensions of a companion annotation, in order of preference (REVIEW_SPEC §5, §12).
COMPANION_EXTS = ('.mzd', '.TextGrid')


def companion_textgrid(audio_path: str, pool: list[str]) -> Optional[str]:
    """The annotation beside an audio file among ``pool`` (``<stem>.mzd``, else
    ``<stem>.TextGrid``), or None (REVIEW_SPEC §5)."""
    segs = _segments(audio_path.replace('\\', '/'))
    dirs = segs[:-1]
    stem = re.sub(r'\.[^.]*$', '', segs[-1] if segs else '')
    for ext in COMPANION_EXTS:
        want = (stem + ext).lower()
        best, top = 0, []
        for cand in pool:
            cs = _segments(cand.replace('\\', '/'))
            if not cs or cs[-1].lower() != want:
                continue
            score = 1 + _trailing_match(dirs, cs[:-1])
            if score > best:
                best, top = score, [cand]
            elif score == best:
                top.append(cand)
        if len(top) == 1:
            return top[0]
        if top:
            return None
    return None


def companion_textgrid_on_disk(audio_path: str) -> Optional[str]:
    """``<stem>.mzd``, else ``<stem>.TextGrid`` (any case) in the audio's own directory."""
    audio = Path(audio_path)
    try:
        names = [p.name for p in audio.parent.iterdir()]
    except OSError:
        return None
    hit = companion_textgrid(audio.name, names)
    return str(audio.parent / hit) if hit else None


# ── Opening a row ────────────────────────────────────────────────────────

def row_view(time: Optional[float], start: Optional[float], end: Optional[float],
             duration: float) -> RowView:
    """View, cursor and selection for a valid row (REVIEW_SPEC §6)."""
    pad = VIEW['padding_s']
    interval = start is not None and end is not None
    lo = (start if interval else time) - pad
    hi = (end if interval else time) + pad
    width = hi - lo
    if width < VIEW['min_window_s']:
        grow = (VIEW['min_window_s'] - width) / 2
        lo, hi = lo - grow, hi + grow
    if lo < 0:
        hi, lo = hi - lo, 0.0
    if hi > duration:
        lo, hi = max(0.0, lo - (hi - duration)), duration
    return RowView(
        (lo, hi),
        time if time is not None else start,
        (start, end) if interval else None,
    )


# ── Writing ──────────────────────────────────────────────────────────────

def _quote(cell: str, delimiter: str) -> str:
    if delimiter in cell or re.search(r'["\r\n]|^\s|\s\Z', cell):
        return '"' + cell.replace('"', '""') + '"'
    return cell


def format_time(t: float) -> str:
    """A measurement time as written (``review_time``, ``ozen_time``)."""
    return f"{t:.{OUTPUT['time_decimals']}f}"


def format_boundary(t: float) -> str:
    """A reviewed boundary as written (``review_start``, ``review_end``)."""
    return f"{t:.{BOUNDARIES['decimals']}f}"


def write_table(table: Table, reviews: list[dict], measure_columns: Sequence[str] = ()) -> str:
    """The table with the review columns filled in (REVIEW_SPEC §7).

    Columns: review_flag / review_comment, review_time, review_start /
    review_end, then ``ozen_<name>``.

    ``reviews[i]`` is ``{'flag', 'comment'}`` for row i, optionally with
    ``'time'`` (a number, or None to clear ``review_time``; absent = keep the
    cell) and ``'measures'`` (Ozen's values by name, already formatted;
    absent = keep the cells) and ``'bounds'`` (``(start, end)``, or None for
    empty cells; absent = keep the ``review_start`` / ``review_end`` cells).
    ``measure_columns`` names the ``ozen_<name>``
    columns, ``time`` first and then registry order.
    """
    keys = [header_key(h) for h in table.headers]
    headers = list(table.headers)

    def column(name: str, append: bool) -> int:
        k = header_key(name)
        if k in keys:
            return keys.index(k)
        if append:
            headers.append(name)
            return len(headers) - 1
        return -1

    flag_idx = column(OUTPUT['flag'], True)
    comment_idx = column(OUTPUT['comment'], True)
    any_time = any(rv.get('time') is not None for rv in reviews)
    time_idx = column(OUTPUT['time'], any_time)
    any_bounds = any(rv.get('bounds') is not None for rv in reviews)
    start_idx = column(OUTPUT['start'], any_bounds)
    end_idx = column(OUTPUT['end'], any_bounds)
    measure_idx = [column(OUTPUT['measure_prefix'] + m, True) for m in measure_columns]
    d = table.delimiter
    lines = [*table.comments, d.join(_quote(h, d) for h in headers)]
    for i, cells in enumerate(table.rows):
        out = list(cells) + [''] * (len(headers) - len(cells))
        rv = reviews[i] if i < len(reviews) else {}
        # A flag this spec doesn't know ('good', 'x') is kept until the row is flagged
        old = out[flag_idx]
        out[flag_idx] = rv.get('flag') or (old if old.strip() and not parse_flag(old) else '')
        out[comment_idx] = re.sub(r'\r\n|\r|\n', ' ', rv.get('comment', '') or '')
        if time_idx != -1 and 'time' in rv:
            out[time_idx] = '' if rv['time'] is None else format_time(rv['time'])
        if 'bounds' in rv:
            b = rv['bounds']
            if start_idx != -1:
                out[start_idx] = '' if b is None else format_boundary(b[0])
            if end_idx != -1:
                out[end_idx] = '' if b is None else format_boundary(b[1])
        if rv.get('measures'):
            for m, k in zip(measure_columns, measure_idx):
                v = rv['measures'].get(m)
                out[k] = '' if v is None else str(v)
        lines.append(d.join(_quote(c, d) for c in out))
    return '\n'.join(lines) + '\n'


def sidecar_path(table_path: str) -> Path:
    """``<stem>.review.<ext>`` next to the input table."""
    p = Path(table_path)
    return p.with_name(f'{p.stem}.review{p.suffix}')


# ── Opening a folder ─────────────────────────────────────────────────────

@dataclass
class TablePick:
    table: Optional[str]            # the table, when there is no choice to make
    choose: list[str] = field(default_factory=list)   # several: the user picks one


def pick_table(files: Sequence[str]) -> TablePick:
    """The table among a folder's files (paths relative to the folder, ``/``-separated).

    Raises ``ValueError('no_table')`` when the folder's top has none.
    """
    tops = [f for f in files if '/' not in f and not f.startswith('.')
            and f.lower().endswith(('.csv', '.tsv'))]
    lower = {f.lower() for f in tops}

    def earlier_review(f: str) -> bool:
        stem, _, ext = f.rpartition('.')
        return stem.lower().endswith('.review') and f'{stem[:-7]}.{ext}'.lower() in lower

    cands = [f for f in tops if not earlier_review(f)]
    named = [f for f in cands if f.lower() in ('review.csv', 'review.tsv')]
    if len(named) == 1:
        return TablePick(named[0])
    if len(cands) == 1:
        return TablePick(cands[0])
    if not cands:
        raise ValueError('no_table')
    return TablePick(None, sorted(cands, key=lambda f: (f.lower(), f)))
