"""The open .mzd document (aligner-doc): while one is open, it is the
annotation, and the editor's tiers are drawn from it.  The editor's actions
(``AnnotationEditorWidget``, through its ``doc_editor``) come here, become
the core's edits (``edit.py``), and either change the document (one undo
step) or are refused with a message.  Edits are logged in the document under
the user's name (asked once, remembered by MainWindow) and tool ``ozen``.

No Qt: MainWindow gives the callbacks.  The desktop twin of ozen-web's
``src/lib/stores/mzd.ts``.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import mzd_core as M
from .edit import (DocView, Move, apply_edits, coalesce_edits, doc_view, explain, merge_edits, move_edits,
                   uncoalesce_edits,
                   place_edits, ratify_edits, restore_edits, split_edits, text_edits, is_fixed_boundary)
from ..annotation.tier import AnnotationSet, Tier
from ..review.boundaries import BoundaryRef

TOOL = 'ozen'
_MZD_EXT = re.compile(r'\.mzd(\.gz)?$', re.IGNORECASE)
_MZD_HEAD = re.compile(r'^﻿?\s*(format:\s*"?[A-Za-z0-9_-]+-doc/|\{\s*"format"\s*:\s*"[A-Za-z0-9_-]+-doc/)')

#: One run of edits per Ozen session (the document's log adds up its changes).
_session_at: Optional[str] = None


def session_at() -> str:
    global _session_at
    if _session_at is None:
        _session_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return _session_at


def is_mzd(name: str, data: Optional[bytes] = None) -> bool:
    """A .mzd document: by its extension, or by its content (gzip, or ``format: "<name>-doc/``)."""
    if _MZD_EXT.search(str(name)):
        return True
    if data is None:
        try:
            with open(name, 'rb') as f:
                data = f.read(64)
        except OSError:
            return False
    if data[:2] == b'\x1f\x8b':
        return True
    return bool(_MZD_HEAD.match(data[:64].decode('utf-8', 'replace')))


def read_document(path) -> tuple[dict, bool]:
    """A .mzd file (YAML or JSON, gzipped or not): the document, and whether it was gzipped."""
    data = Path(path).read_bytes()
    return M.load_bytes(data), data[:2] == b'\x1f\x8b'


def mzd_path(path: str) -> str:
    """``path`` as a .mzd file name (``.mzd`` kept; ``.mzd.gz`` -> ``.mzd``; another extension replaced)."""
    p = str(path)
    if re.search(r'\.mzd$', p, re.IGNORECASE):
        return p
    if re.search(r'\.mzd\.gz$', p, re.IGNORECASE):
        return p[:-3]
    return re.sub(r'(\.[^./\\]*)?$', '.mzd', p, count=1)


def annotation_set(view: DocView, duration: float) -> AnnotationSet:
    """The document's tiers as Ozen's (each ``Tier.mzd`` = its ``DocTier``)."""
    end = max([duration] + [t.intervals[-1].end for t in view.tiers if t.intervals])
    tiers = []
    for t in view.tiers:
        tier = Tier.from_intervals(t.name, [(iv.start, iv.end, iv.text) for iv in t.intervals]) \
            if t.intervals else Tier(t.name, 0.0, end)
        tier.mzd = t
        tiers.append(tier)
    return AnnotationSet.from_tiers(tiers, end)


class DocEditor:
    """The open document and the editor's actions on it.

    Callbacks: ``show()`` draws the tiers from ``view`` again; ``changed()``
    after an applied edit (dirty, undo order, review); ``message(text)`` a
    refusal; ``ask_who()`` the user's name ('' = none); ``push_undo(doc,
    move)`` the state before an edit.
    """

    def __init__(self, show: Callable[[], None], changed: Callable[[], None],
                 message: Callable[[str], None], ask_who: Callable[[], str],
                 push_undo: Callable[[dict, Optional[Move]], None]):
        self._show = show
        self._changed = changed
        self._message = message
        self._ask_who = ask_who
        self._push_undo = push_undo
        self.doc: Optional[dict] = None
        self.view: Optional[DocView] = None
        #: The file it came from (Save writes there).
        self.path: Optional[str] = None
        #: Whether it was gzipped (saved the same way).
        self.gzip = False

    # ── State ────────────────────────────────────────────────────────────

    def active(self) -> bool:
        return self.doc is not None

    def open(self, doc: dict, path: Optional[str] = None, gzip: bool = False) -> None:
        self.doc = doc
        self.path = path
        self.gzip = gzip
        self.view = doc_view(doc)

    def close(self) -> None:
        self.doc = self.view = self.path = None
        self.gzip = False

    def set_doc(self, doc: dict) -> None:
        """Back to ``doc`` (undo), drawn again."""
        self.doc = doc
        self.view = doc_view(doc)
        self._show()

    def annotations(self, duration: float) -> AnnotationSet:
        return annotation_set(self.view, duration)

    def is_fixed(self, tier_idx: int, index: int) -> bool:
        """Whether boundary ``index`` (between intervals index-1 and index) is an edge shown, not movable, here."""
        return (self.view is not None and 0 <= tier_idx < len(self.view.tiers)
                and is_fixed_boundary(self.view.tiers[tier_idx], index))

    def session(self) -> Optional[dict]:
        who = self._ask_who().strip()
        if not who:
            self._message('Not done: edits to a .mzd document are logged under your name '
                          '(Annotation > Document > Editor Name...).')
            return None
        return {'who': who, 'tool': TOOL, 'at': session_at()}

    # ── Edits ────────────────────────────────────────────────────────────

    def commit(self, make: Callable[[dict], list], move: Optional[Move] = None) -> bool:
        """Apply the edits ``make(doc)`` (all or nothing).  Refused: the tiers
        are drawn from the document again and the message says why."""
        if self.doc is None:
            return False
        cur = self.doc
        try:
            edits = make(cur)
            if not edits:
                self._show()
                return False
            s = self.session()
            if s is None:
                self._show()
                return False
            nxt = apply_edits(cur, edits, s)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            self._message(explain(e))
            self._show()
            return False
        self._push_undo(cur, move)
        self.doc = nxt
        self.view = doc_view(nxt)
        self._message('')
        self._show()
        self._changed()
        return True

    def move(self, refs: Sequence[BoundaryRef], time: float, move: Optional[Move] = None) -> bool:
        return self.commit(lambda d: move_edits(self.view.tiers, refs, time), move)

    def text(self, tier_idx: int, index: int, text: str) -> bool:
        return self.commit(lambda d: text_edits(d, self.view.tiers, tier_idx, index, text))

    def split(self, tier_idx: int, time: float) -> bool:
        return self.commit(lambda d: split_edits(d, self.view.tiers, tier_idx, time))

    def merge(self, tier_idx: int, index: int) -> bool:
        return self.commit(lambda d: merge_edits(d, self.view.tiers, tier_idx, index))

    def ratify(self, tier_idx: int, index: int) -> bool:
        return self.commit(lambda d: ratify_edits(self.view.tiers, tier_idx, index))

    def restore(self, path: dict, start: float, end: float) -> bool:
        """Place a deleted phone again over [start, end]."""
        return self.commit(lambda d: restore_edits(path, start, end))

    def coalesce(self, path: dict, direction: str) -> bool:
        """Phone (slot) ``path`` is realised by its neighbour ``direction`` ('next' | 'prev'): a person's fusion."""
        return self.commit(lambda d: coalesce_edits(path, direction))

    def uncoalesce(self, path: dict) -> bool:
        """Undo a fusion: the slot stays deleted, realised by nothing."""
        return self.commit(lambda d: uncoalesce_edits(path))

    def place(self, path: dict, start: float, end: float) -> bool:
        """Give an untimed word or phone the times [start, end]."""
        def make(d):
            s = self.session()
            return place_edits(d, path, start, end, s) if s else []
        return self.commit(make)

    def refuse(self, message: str) -> None:
        self._message(message)

    # ── Files ────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Write the document (YAML; gzipped when it came gzipped)."""
        M.write(self.doc, path, gzip=self.gzip)

    def textgrid(self) -> str:
        return M.to_textgrid(self.doc)
