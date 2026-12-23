"""Ozen's editor on a .mzd document (aligner-doc, the vendored core in
``mzd_core.py``): the document's tiers as Ozen draws them, and the editor's
actions (drag, add / remove a boundary, type a label, ratify, place,
restore, fuse / unfuse) as the core's edits (``EDITING.md``).  Pure, no Qt: the document
controller (``document.py``) applies the edits and keeps the document.

A port of ozen-web's ``src/lib/mzd/edit.ts``; the two give the same edits
for the same action (tests/test_mzd.py runs the web's cases).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from . import mzd_core as M
from ..review.boundaries import BoundaryRef, BTier, linked_boundaries

Path_ = dict  # {"u": int, "w"?: int, "p"?: int, "n"?: int}


@dataclass
class Move:
    """A committed move (tier names, from, to), so its undo can take the review rows back."""
    tiers: list
    frm: float
    to: float


class EditRefused(ValueError):
    """An action the document does not allow; the message is for the user."""


@dataclass
class DocInterval:
    start: float
    end: float
    text: str
    #: The document object this interval is (or, for a gap, lies in), or None.
    path: Optional[Path_]
    #: An empty stretch, not an object of the document.
    gap: bool


@dataclass
class DocTier:
    name: str
    kind: str                      # 'words' | 'utterance' | 'phones'
    speaker: Optional[str]
    intervals: list[DocInterval] = field(default_factory=list)
    #: The phones tier: deleted phones where they would be (``Mark``); empty on the others.
    marks: list = field(default_factory=list)


@dataclass
class DeletedPhone:
    path: Path_
    phone: str
    word: str
    #: Who deleted it: rule, aligner or person.
    cause: str
    #: Where it would be: the end of the placed phone before it in its word, else the word's start,
    #: else the next placed phone's start; None in an untimed word.
    at: Optional[float] = None
    #: Realised by the adjacent placed phone (coalescence): 'next' | 'prev', if so.
    into: Optional[str] = None
    #: The phone that realises it, when ``into`` is set.
    realiser: Optional[str] = None


@dataclass
class MarkItem:
    path: Path_
    phone: str
    into: Optional[str] = None


@dataclass
class Mark:
    """.mzd phones tier: deleted phones, drawn as faint marks where they would be."""
    time: float
    label: str
    title: str
    #: ``"u.w"`` of the word they belong to.
    word: str
    #: The deleted phones at this place, and the neighbour that realises each (``into``), if any.
    items: list[MarkItem] = field(default_factory=list)
    #: Some of them are realised by a neighbour (fused): drawn joined to it ('next' | 'prev').
    fused: Optional[str] = None


@dataclass
class DocView:
    tiers: list[DocTier]
    #: The words and phones without a start or an end (``to_tiers``' ``untimed``).
    untimed: list[dict]
    deleted: list[DeletedPhone]


def _is_object(kind: str, path: Optional[Path_]) -> bool:
    if not path:
        return False
    if kind == 'utterance':
        return True
    if kind == 'words':
        return 'w' in path
    return 'p' in path or 'n' in path


def _placed(p: dict) -> bool:
    return not p.get('deleted') and 'start' in p and 'end' in p


def _adjacent_placed(u: dict, wi: int, pi: int, direction: str) -> Optional[tuple]:
    """The placed phone right next to slot ``pi`` of word ``wi`` (across the word edge too): (phone, word), or None."""
    words = u.get('words') or []
    w = words[wi]
    ph = w.get('phones') or []
    if direction == 'next':
        if pi + 1 < len(ph):
            return (ph[pi + 1], w) if _placed(ph[pi + 1]) else None
        nw = words[wi + 1] if wi + 1 < len(words) else None
        f = (nw.get('phones') or [None])[0] if nw else None
        return (f, nw) if f is not None and _placed(f) else None
    if pi > 0:
        return (ph[pi - 1], w) if _placed(ph[pi - 1]) else None
    pw = words[wi - 1] if wi > 0 else None
    last = (pw.get('phones') or [None])[-1] if pw else None
    return (last, pw) if last is not None and _placed(last) else None


def _deleted_at(w: dict, i: int) -> Optional[float]:
    """A deleted phone's place in its word's time (see ``DeletedPhone.at``)."""
    ph = w.get('phones') or []
    for j in range(i - 1, -1, -1):
        if _placed(ph[j]):
            return ph[j]['end']
    if 'start' in w:
        return w['start']
    for j in range(i + 1, len(ph)):
        if _placed(ph[j]):
            return ph[j]['start']
    return w.get('end')


def _marks(deleted: Sequence[DeletedPhone]) -> list[Mark]:
    """Deleted phones, drawn on the phones tier where they would be (consecutive ones at one place share a mark)."""
    marks: list[Mark] = []
    for d in deleted:
        if d.at is None:
            continue
        last = marks[-1] if marks else None
        by = 'a person' if d.cause == 'person' else f'the {d.cause}'
        title = (f'/{d.phone}/ of "{d.word}" is realised by {d.realiser} (fused; marked by {by})' if d.realiser
                 else f'/{d.phone}/ of "{d.word}", deleted by {by}')
        item = MarkItem(d.path, d.phone, d.into)
        fused = d.into if d.realiser else None
        word = f"{d.path['u']}.{d.path['w']}"
        if last is not None and last.time == d.at and last.word == word and last.fused == fused:
            if fused == 'next':
                last.label = re.sub('‿$', f' {d.phone}‿', last.label)
            elif fused == 'prev':
                last.label = f'{last.label} {d.phone}'
            else:
                last.label = last.label[:-1] + f' {d.phone})'
            last.title += f'\n{title}'
            last.items.append(item)
        else:
            label = f'{d.phone}‿' if fused == 'next' else f'‿{d.phone}' if fused == 'prev' else f'({d.phone})'
            marks.append(Mark(d.at, label, title, word, [item], fused))
    return marks


def doc_view(doc: dict) -> DocView:
    """The document as Ozen's tiers: every interval carries its path; gaps are marked."""
    tv = M.to_tiers(doc)
    deleted: list[DeletedPhone] = []
    for ui, u in enumerate(doc['utterances']):
        for wi, w in enumerate(u.get('words') or []):
            for pi, p in enumerate(w.get('phones') or []):
                if not p.get('deleted'):
                    continue
                d = DeletedPhone({'u': ui, 'w': wi, 'p': pi}, p['phone'], M.word_text(w), p['deleted'],
                                 _deleted_at(w, pi))
                if p.get('into'):
                    d.into = p['into']
                    r = _adjacent_placed(u, wi, pi, p['into'])
                    if r is not None:
                        d.realiser = f'/{r[0]["phone"]}/ of "{M.word_text(r[1])}"'
                        # drawn at the realiser's edge that touches the slot
                        d.at = r[0]['start'] if p['into'] == 'next' else r[0]['end']
                deleted.append(d)
    marks = _marks(deleted)
    tiers = []
    for t in tv['tiers']:
        ivs = []
        for start, end, label, path in t['intervals']:
            obj = _is_object(t['kind'], path)
            # An utterance shows its plain text (what editing it changes), not the aligner's line
            text = M.plain_text(doc['utterances'][path['u']]) if obj and t['kind'] == 'utterance' else label
            ivs.append(DocInterval(start, end, text, path, not obj))
        tiers.append(DocTier(t['name'], t['kind'], t.get('speaker'), ivs,
                             list(marks) if t['kind'] == 'phones' else []))
    return DocView(tiers, tv['untimed'], deleted)


def btiers(tiers: Sequence[DocTier]) -> list[BTier]:
    """The tiers as the review's ``BTier`` (for ``linked_boundaries``)."""
    return [BTier(t.name, 'interval', tuple((iv.start, iv.end, iv.text) for iv in t.intervals)) for t in tiers]


def boundary_targets(tiers: Sequence[DocTier], refs: Sequence[BoundaryRef]) -> list[dict]:
    """The document edges at these boundaries: the object ending there and the one starting there."""
    out: list[dict] = []
    seen: set = set()

    def add(path, edge):
        if not path:
            return
        key = (tuple(sorted(path.items())), edge)
        if key in seen:
            return
        seen.add(key)
        out.append({'path': path, 'edge': edge})

    for tier, index in refs:
        if not 0 <= tier < len(tiers):
            continue
        iv = tiers[tier].intervals
        left = iv[index - 1] if 0 < index <= len(iv) else None
        right = iv[index] if 0 <= index < len(iv) else None
        if left is not None and not left.gap:
            add(left.path, 'end')
        if right is not None and not right.gap:
            add(right.path, 'start')
    return out


def structural_links(tiers: Sequence[DocTier], ref: BoundaryRef) -> list[BoundaryRef]:
    """The boundaries a drag of ``ref`` moves in a document: those at the same
    time (within 1 ms) on the other tiers that belong to the same utterances
    (a word's edge with its first or last phone's, an utterance's with its
    words'), not another speaker's that happen to sit there.  Independent of
    "Move Linked Boundaries": in a document they are one boundary.
    """
    ref = BoundaryRef(*ref)

    def utts(r: BoundaryRef) -> list[int]:
        if not 0 <= r.tier < len(tiers):
            return []
        iv = tiers[r.tier].intervals
        side = [iv[r.index - 1] if 0 < r.index <= len(iv) else None, iv[r.index] if 0 <= r.index < len(iv) else None]
        return [x.path['u'] for x in side if x is not None and not x.gap and x.path]

    own = set(utts(ref))
    if not own:
        return [ref]
    return [r for i, r in enumerate(linked_boundaries(btiers(tiers), ref))
            if i == 0 or any(u in own for u in utts(r))]


def is_fixed_boundary(tier: DocTier, index: int) -> bool:
    """A boundary between two gaps: an utterance's or word's edge shown on a lower tier, not movable there."""
    iv = tier.intervals
    return 0 < index < len(iv) and iv[index - 1].gap and iv[index].gap


def move_edits(tiers: Sequence[DocTier], refs: Sequence[BoundaryRef], time: float) -> list[dict]:
    """Move the boundaries ``refs`` (a boundary and, with linking, those at the same time) to ``time``."""
    targets = boundary_targets(tiers, refs)
    if not targets:
        raise EditRefused('This boundary is the edge of an utterance or a word: move it on that tier.')
    return [{'kind': 'move', 'targets': targets, 'time': time}]


_KIND_NAME = {'utterance': 'utterance', 'words': 'word', 'phones': 'phone'}


def typed_word(text: str) -> str:
    """A word as typed: the part after the last ``||`` of the aligner's ``k-ae-t||cat`` label; one word, no spaces."""
    w = text.split('||')[-1].strip()
    if re.search(r'\s', w):
        raise EditRefused('A word is one word without spaces. To make two, add a boundary inside it first.')
    return w


def _typed_phone(text: str) -> str:
    p = text.strip()
    if re.search(r'\s', p):
        raise EditRefused('A phone is one symbol without spaces.')
    return p


def _phone_before(doc: dict, path: Path_, time: float) -> int:
    """The index of the last placed phone of word ``path`` that ends by ``time`` (-1: none)."""
    try:
        phones = doc['utterances'][path['u']]['words'][path['w']].get('phones') or []
    except (IndexError, KeyError):
        phones = []
    after = -1
    for i, p in enumerate(phones):
        if 'end' in p and 'start' in p and p['end'] <= time + 1e-9:
            after = i
    return after


def text_edits(doc: dict, tiers: Sequence[DocTier], tier_idx: int, index: int, typed: str) -> list[dict]:
    """A label typed into interval ``index`` of tier ``tier_idx``.  On an object:
    its new text (empty: remove the utterance or word, delete the phone).  On a
    gap: a new object filling it.
    """
    if not 0 <= tier_idx < len(tiers) or not 0 <= index < len(tiers[tier_idx].intervals):
        return []
    tier = tiers[tier_idx]
    iv = tier.intervals[index]
    kind = tier.kind
    text = typed.strip()
    path = iv.path
    if not iv.gap and path:
        if kind == 'utterance':
            return [{'kind': 'utt_remove', 'path': path}] if text == '' else [{'kind': 'utt_text', 'path': path, 'text': text}]
        if kind == 'words':
            return [{'kind': 'word_remove', 'path': path}] if text == '' else \
                [{'kind': 'word_text', 'path': path, 'text': typed_word(text)}]
        if 'n' in path:
            raise EditRefused('A filler (noise or garbage) keeps its label: move it, or ratify its times.')
        return [{'kind': 'delete', 'path': path}] if text == '' else \
            [{'kind': 'relabel', 'path': path, 'phone': _typed_phone(text)}]
    if text == '':
        return []
    if kind == 'utterance':
        e = {'kind': 'utt_add', 'start': iv.start, 'end': iv.end, 'text': text}
        if tier.speaker is not None:
            e['speaker'] = tier.speaker
        return [e]
    if kind == 'words':
        if not path:
            raise EditRefused('A word goes inside an utterance: add the utterance first.')
        return [{'kind': 'word_add', 'path': {'u': path['u']}, 'word': typed_word(text), 'start': iv.start, 'end': iv.end}]
    if not path or 'w' not in path:
        raise EditRefused('A phone goes inside a word: add the word first.')
    wpath = {'u': path['u'], 'w': path['w']}
    return [{'kind': 'insert', 'path': wpath, 'after': _phone_before(doc, wpath, iv.start),
             'phone': _typed_phone(text), 'start': iv.start, 'end': iv.end}]


def split_edits(doc: dict, tiers: Sequence[DocTier], tier_idx: int, time: float) -> list[dict]:
    """A boundary added at ``time`` on tier ``tier_idx``: split the utterance, word or phone there."""
    if not 0 <= tier_idx < len(tiers):
        return []
    tier = tiers[tier_idx]
    iv = next((x for x in tier.intervals if x.start < time < x.end), None)
    if iv is None:
        return []
    kind = tier.kind
    if iv.gap or not iv.path:
        art = 'an' if kind == 'utterance' else 'a'
        raise EditRefused(f'To add {art} {_KIND_NAME[kind]} here, type its label into the empty interval.')
    path = iv.path
    if kind == 'utterance':
        return [{'kind': 'utt_split', 'path': path, 'time': time}]
    if kind == 'words':
        w = M.word_text(doc['utterances'][path['u']]['words'][path['w']])
        return [{'kind': 'word_split', 'path': path, 'time': time, 'words': [w, w]}]
    if 'n' in path:
        raise EditRefused('A filler cannot be split.')
    # A phone: it ends at the time, and a copy of it fills the rest (relabel the copy)
    phone = doc['utterances'][path['u']]['words'][path['w']]['phones'][path['p']]
    return [
        {'kind': 'move', 'targets': [{'path': path, 'edge': 'end'}], 'time': time},
        {'kind': 'insert', 'path': {'u': path['u'], 'w': path['w']}, 'after': path['p'], 'phone': phone['phone'],
         'start': time, 'end': phone.get('end')},
    ]


def merge_edits(doc: dict, tiers: Sequence[DocTier], tier_idx: int, index: int) -> list[dict]:
    """The boundary at the start of interval ``index`` removed: join the two utterances or words."""
    if not 0 <= tier_idx < len(tiers):
        return []
    tier = tiers[tier_idx]
    if not 0 < index < len(tier.intervals):
        return []
    left, right = tier.intervals[index - 1], tier.intervals[index]
    if left.gap or right.gap or not left.path or not right.path:
        raise EditRefused('Only the boundary between two utterances or two words can be removed; drag this one instead.')
    if tier.kind == 'utterance':
        return [{'kind': 'utt_merge', 'path': left.path}]
    if tier.kind == 'words':
        lw = doc['utterances'][left.path['u']]['words'][left.path['w']]
        rw = doc['utterances'][right.path['u']]['words'][right.path['w']]
        return [{'kind': 'word_merge', 'path': left.path, 'word': M.word_text(lw) + M.word_text(rw)}]
    raise EditRefused('Two phones cannot be joined: delete one (clear its label), then move the boundary.')


def ratify_edits(tiers: Sequence[DocTier], tier_idx: int, index: int) -> list[dict]:
    """A person checked the times of interval ``index`` of tier ``tier_idx``."""
    iv = tiers[tier_idx].intervals[index] \
        if 0 <= tier_idx < len(tiers) and 0 <= index < len(tiers[tier_idx].intervals) else None
    if iv is None or iv.gap or not iv.path:
        raise EditRefused('Select an utterance, word or phone to ratify its times.')
    return [{'kind': 'ratify', 'path': iv.path}]


def restore_edits(path: Path_, start: float, end: float) -> list[dict]:
    """Restore a deleted phone over [start, end]."""
    return [{'kind': 'restore', 'path': path, 'start': start, 'end': end}]


def coalesce_edits(path: Path_, direction: str) -> list[dict]:
    """Slot ``path`` is realised by its adjacent placed phone ``direction`` (coalescence; the slot becomes deleted)."""
    return [{'kind': 'coalesce', 'path': path, 'with': direction}]


def uncoalesce_edits(path: Path_) -> list[dict]:
    """Slot ``path`` is no longer realised by its neighbour (it stays deleted)."""
    return [{'kind': 'uncoalesce', 'path': path}]


def place_edits(doc: dict, path: Path_, start: float, end: float, session: dict) -> list[dict]:
    """Give an untimed word or phone the times [start, end] (it then shows on its tier)."""
    s = {'kind': 'move', 'targets': [{'path': path, 'edge': 'start'}], 'time': start}
    e = {'kind': 'move', 'targets': [{'path': path, 'edge': 'end'}], 'time': end}
    # One order may pass through a start after the old end: use the order that works
    try:
        apply_edits(doc, [s, e], session)
        return [s, e]
    except ValueError:
        return [e, s]


def apply_edits(doc: dict, edits: Sequence[dict], session: dict) -> dict:
    """``edits`` applied in turn (all or nothing; the core raises on the first refused)."""
    for e in edits:
        doc = M.apply_edit(doc, e, session)
    return doc


_WHY = {
    'order': 'its start would not be before its end',
    'outside': 'it would leave its word or utterance',
    'overlap': 'it would overlap its neighbour',
    'children': 'its phones or words would be left outside it',
    'deleted': 'that phone is deleted',
    'not_deleted': 'that phone is not deleted',
    'untimed': 'it has no times yet',
    'speaker': "words go only under the aligned speaker's utterances",
    'splits_word': 'a word lies across that time (split or move the word first)',
    'splits_phone': 'a phone lies across that time',
    'text_unsplittable': "the utterance's text does not spell its words, so Ozen can't tell where to cut it "
                         "(edit the text first)",
    'not_adjacent': 'there is no next one to join (to fuse: a placed phone right next to it, in the same utterance)',
    'inserted': 'a phone a person or the aligner inserted cannot be fused into a neighbour (delete it instead)',
    'not_coalesced': 'that phone is not fused with a neighbour',
    'bad_edit': 'the edit is not valid',
}


def explain(err: BaseException) -> str:
    """A refusal (ours or the core's) as a message for the user."""
    if isinstance(err, EditRefused):
        return str(err)
    code = getattr(err, 'code', None)
    if code and code in _WHY:
        return f'Not done: {_WHY[code]}. ({err})'
    return f'Not done: {err}'
