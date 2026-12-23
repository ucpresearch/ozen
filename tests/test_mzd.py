"""The vendored aligner-doc core (ozen/mzd/, from the aligner) against its shared
vectors, and Ozen's translation of editor actions into its edits
(ozen/mzd/edit.py; the cases of ozen-web's tests/mzd.test.mjs)."""

import copy
import gzip
import json
from pathlib import Path

import pytest

from ozen.mzd import mzd_core as M
from ozen.mzd.edit import (EditRefused, Mark, MarkItem, apply_edits, coalesce_edits, uncoalesce_edits, doc_view, explain, is_fixed_boundary, merge_edits,
                           move_edits, place_edits, ratify_edits, split_edits, structural_links, text_edits, btiers)
from ozen.mzd.document import DocEditor, annotation_set, is_mzd, mzd_path
from ozen.review.boundaries import BoundaryRef, linked_boundaries

V = Path(M.__file__).with_name('vectors')
CASES = json.loads((V / 'edits.json').read_text(encoding='utf-8'))
ROUNDTRIP = sorted(p.stem for p in (V / 'roundtrip').glob('*.mzd') if not p.name.endswith('.out.mzd'))


@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_edit_vector(case):
    before = copy.deepcopy(case['before'])
    snap = M.dumps(before)
    if 'error' in case:
        with pytest.raises(M.AlignerDocError) as e:
            M.apply_edit(before, case['edit'], case['session'])
        assert e.value.code == case['error']
    else:
        got = M.apply_edit(before, case['edit'], case['session'])
        assert M.dumps(got) == case['after_mzd']
    assert M.dumps(before) == snap, 'input unchanged'


@pytest.mark.parametrize('name', ROUNDTRIP)
def test_roundtrip(name):
    rt = V / 'roundtrip'
    text = (rt / f'{name}.mzd').read_text(encoding='utf-8')
    out = rt / f'{name}.out.mzd'
    canon = out.read_text(encoding='utf-8') if out.exists() else text
    doc = M.loads(text)
    assert M.dumps(doc) == canon
    assert M.dumps(M.load_bytes(gzip.compress(canon.encode('utf-8')))) == canon
    assert M.to_textgrid(doc) == (rt / f'{name}.TextGrid').read_text(encoding='utf-8')
    assert M.to_tiers(doc) == json.loads((rt / f'{name}.tiers.json').read_text(encoding='utf-8'))


def test_any_name_tag_is_read_and_kept():
    text = (V / 'roundtrip' / 'alignment.mzd').read_text(encoding='utf-8').replace('aligner-doc/1', 'other_name-doc/1')
    assert text.startswith('format: "other_name-doc/1"')
    assert M.dumps(M.loads(text)) == text
    for bad in ('other-doc/2', '-doc/1', 'doc/1', 'a b-doc/1'):
        with pytest.raises(M.AlignerDocError):
            M.loads(text.replace('other_name-doc/1', bad))


def test_vendored_files_match_ozen_web():
    """When the ozen-web checkout sits beside this one, the vendored files are the same bytes."""
    web = Path(__file__).resolve().parents[2] / 'ozen-web' / 'src' / 'lib' / 'mzd'
    if not web.is_dir():
        pytest.skip('ozen-web checkout not beside this one')
    here = Path(M.__file__).parent
    names = ['LICENSE', 'EDITING.md', 'vectors/edits.json'] + \
        [f'vectors/roundtrip/{p.name}' for p in (here / 'vectors' / 'roundtrip').iterdir()]
    for n in names:
        assert (here / n).read_bytes() == (web / n).read_bytes(), n


# ── Ozen's editor actions as edits ─────────────────────────────────────────

S = {'who': 'tester', 'tool': 'ozen', 'at': '2026-11-24T00:00:00Z'}


def alignment():
    return M.loads((V / 'roundtrip' / 'alignment.mzd').read_text(encoding='utf-8'))


def tier_of(v, kind):
    return next(i for i, t in enumerate(v.tiers) if t.kind == kind)


def at(v, kind, t):
    return next(i for i, iv in enumerate(v.tiers[tier_of(v, kind)].intervals) if abs(iv.start - t) < 1e-9)


def code(c):
    return lambda e: getattr(e.value, 'code', None) == c


def test_doc_view_tiers_paths_gaps_utterance_text():
    doc = alignment()
    v = doc_view(doc)
    assert [t.kind for t in v.tiers] == ['words', 'utterance', 'phones']
    utt = v.tiers[1].intervals[1]
    assert utt.text == 'the k-ae-t'
    assert utt.gap is False
    assert v.tiers[0].intervals[1].gap is True
    d = v.deleted[0]
    assert (d.path, d.phone, d.word, d.cause, d.at) == ({'u': 0, 'w': 1, 'p': 3}, 't', 'k-ae-t', 'aligner', 1.18)
    assert v.tiers[2].marks[0] == Mark(1.18, '(t)', '/t/ of "k-ae-t", deleted by the aligner', '0.1',
                                       [MarkItem({'u': 0, 'w': 1, 'p': 3}, 't')])
    assert v.tiers[0].marks == []
    # the words tier's 0.1 boundary is an utterance edge between two gaps
    assert is_fixed_boundary(v.tiers[0], 1) is True
    assert is_fixed_boundary(v.tiers[0], 2) is False


def test_linked_drag_of_a_word_edge_moves_the_word_and_its_phone_together():
    doc = alignment()
    v = doc_view(doc)
    ref = BoundaryRef(tier_of(v, 'phones'), at(v, 'phones', 0.3))  # dh start = the start of "the"
    alone = move_edits(v.tiers, [ref], 0.25)
    with pytest.raises(M.AlignerDocError) as e:
        apply_edits(doc, alone, S)
    assert e.value.code == 'outside'
    links = structural_links(v.tiers, ref)
    assert links == linked_boundaries(btiers(v.tiers), ref)
    both = move_edits(v.tiers, links, 0.25)
    assert len(both) == 1
    assert len(both[0]['targets']) == 2
    out = apply_edits(doc, both, S)
    w0 = out['utterances'][0]['words'][0]
    assert w0['start'] == 0.25
    assert w0['phones'][0]['start'] == 0.25
    assert w0['start_by'] == 'given'
    assert out['edits'] == [{**S, 'changes': 1}]
    # a boundary between two phones moves both
    mid = BoundaryRef(tier_of(v, 'phones'), at(v, 'phones', 0.9))
    o2 = apply_edits(doc, move_edits(v.tiers, [mid], 0.95), S)
    ph = o2['utterances'][0]['words'][1]['phones']
    assert [ph[0]['end'], ph[1]['start']] == [0.95, 0.95]
    # an utterance edge shown between two gaps moves nothing
    with pytest.raises(EditRefused):
        move_edits(v.tiers, [BoundaryRef(0, 1)], 0.12)


def test_labels_relabel_delete_word_text_utterance_text_adding_into_gaps():
    doc = alignment()
    v = doc_view(doc)
    P, W, U = tier_of(v, 'phones'), tier_of(v, 'words'), tier_of(v, 'utterance')
    out = apply_edits(doc, text_edits(doc, v.tiers, P, at(v, 'phones', 0.9), 'eh'), S)
    assert out['utterances'][0]['words'][1]['phones'][1] == \
        {'phone': 'eh', 'by': 'person', 'start': 0.9, 'end': 1.15, 'substates': [1, 0, 1]}
    out = apply_edits(doc, text_edits(doc, v.tiers, P, at(v, 'phones', 0.9), ''), S)
    assert out['utterances'][0]['words'][1]['phones'][1]['deleted'] == 'person'
    out = apply_edits(doc, text_edits(doc, v.tiers, W, at(v, 'words', 0.3), 'dh-iy||thee'), S)
    assert out['utterances'][0]['words'][0]['word'] == 'thee'
    with pytest.raises(EditRefused):
        text_edits(doc, v.tiers, W, at(v, 'words', 0.3), 'two words')
    out = apply_edits(doc, text_edits(doc, v.tiers, U, at(v, 'utterance', 0.1), 'the cat'), S)
    assert out['utterances'][0]['text'] == 'the cat'
    # a gap inside an utterance on the words tier becomes a word
    out = apply_edits(doc, text_edits(doc, v.tiers, W, at(v, 'words', 1.18), 'uh'), S)
    w2 = out['utterances'][0]['words'][2]
    assert [w2['word'], w2['start'], w2['end']] == ['uh', 1.18, 1.6]
    # a gap between utterances becomes an utterance
    out = apply_edits(doc, text_edits(doc, v.tiers, U, at(v, 'utterance', 1.6), 'hm'), S)
    assert out['utterances'][1]['text'] == 'hm'
    # a gap outside utterances on the words tier is refused
    with pytest.raises(EditRefused):
        text_edits(doc, v.tiers, W, at(v, 'words', 1.6), 'x')
    # fillers keep their label
    with pytest.raises(EditRefused):
        text_edits(doc, v.tiers, P, at(v, 'phones', 0.79), 'gb')


def test_split_and_merge():
    doc = alignment()
    v = doc_view(doc)
    P, W, U = tier_of(v, 'phones'), tier_of(v, 'words'), tier_of(v, 'utterance')
    out = apply_edits(doc, split_edits(doc, v.tiers, P, 1.0), S)
    ph = out['utterances'][0]['words'][1]['phones']
    assert [[p['phone'], p['start'], p['end'], p.get('by')] for p in ph[1:3]] == \
        [['ae', 0.9, 1, None], ['ae', 1, 1.15, 'person']]
    out = apply_edits(doc, split_edits(doc, v.tiers, W, 0.360001), S)  # at the dh|iy boundary
    assert [[w['word'], w['pron'], w['end']] for w in out['utterances'][0]['words'][:2]] == \
        [['the', ['dh'], 0.360001], ['the', ['iy'], 0.79]]
    with pytest.raises(M.AlignerDocError) as e:
        apply_edits(doc, split_edits(doc, v.tiers, W, 0.5), S)
    assert e.value.code == 'splits_phone'
    assert 'phone lies across' in explain(M.AlignerDocError('x', 'splits_phone'))
    out = apply_edits(doc, split_edits(doc, v.tiers, U, 1.7 - 0.1), S)  # inside "u0" after its last word
    assert len(out['utterances']) == 3
    with pytest.raises(EditRefused):
        split_edits(doc, v.tiers, U, 1.8)  # in a gap
    # the two words of u1 are not adjacent (a gap between): refused
    with pytest.raises(EditRefused):
        merge_edits(doc, v.tiers, W, at(v, 'words', 2.9))
    with pytest.raises(EditRefused):
        merge_edits(doc, v.tiers, P, at(v, 'phones', 0.9))
    # two adjacent words join
    w2 = apply_edits(doc, split_edits(doc, v.tiers, W, 0.360001), S)
    v2 = doc_view(w2)
    back = apply_edits(w2, merge_edits(w2, v2.tiers, W, at(v2, 'words', 0.360001)), S)
    assert [back['utterances'][0]['words'][0]['word'], back['utterances'][0]['words'][0]['pron']] == \
        ['thethe', ['dh iy']]


def test_structural_links_word_with_its_phones_not_another_speaker():
    doc = alignment()
    v = doc_view(doc)
    # the end of "the" (0.79) is its last phone's end; the next is a filler gap: drag from the phones tier
    P = tier_of(v, 'phones')
    links = structural_links(v.tiers, BoundaryRef(P, at(v, 'phones', 0.79)))
    out = apply_edits(doc, move_edits(v.tiers, links, 0.75), S)
    w0 = out['utterances'][0]['words'][0]
    assert [w0['end'], w0['phones'][1]['end']] == [0.75, 0.75]
    # two speakers: an utterance edge of the other speaker at the same time is left alone
    multi = M.loads((V / 'roundtrip' / 'multi_aligned.mzd').read_text(encoding='utf-8'))
    mv = doc_view(multi)
    for ti, t in enumerate(mv.tiers):
        for k in range(1, len(t.intervals)):
            own = {x.path['u'] for x in (t.intervals[k - 1], t.intervals[k]) if not x.gap and x.path}
            for r in structural_links(mv.tiers, BoundaryRef(ti, k))[1:]:
                iv = mv.tiers[r.tier].intervals
                assert any(not x.gap and x.path and x.path['u'] in own for x in (iv[r.index - 1], iv[r.index]))


def test_ratify_and_place():
    doc = alignment()
    v = doc_view(doc)
    W = tier_of(v, 'words')
    out = apply_edits(doc, ratify_edits(v.tiers, W, at(v, 'words', 0.3)), S)
    assert out['utterances'][0]['words'][0]['start_by'] == 'ratified'
    with pytest.raises(EditRefused):
        ratify_edits(v.tiers, W, 0)  # a gap
    untimed = M.loads((V / 'roundtrip' / 'partial.mzd').read_text(encoding='utf-8'))
    uv = doc_view(untimed)
    if uv.untimed:
        it = uv.untimed[0]
        assert place_edits(untimed, it['path'], 0.0, 0.01, S)  # an order is chosen either way


def test_coalescence_fused_marks_fuse_and_unfuse():
    fused = M.loads((Path(__file__).parent / 'fixtures' / 'mzd' / 'fused.mzd').read_text(encoding='utf-8'))
    v = doc_view(fused)
    marks = next(t for t in v.tiers if t.kind == 'phones').marks
    did = next(m for m in marks if m.items[0].phone == 'd' and m.word == '0.0')
    assert [did.time, did.label, did.fused] == [0.3, 'd‿', 'next']
    assert 'realised by /jh/ of "you"' in did.title
    # a plain deleted one (the d of "and") stays where it would be, in brackets
    and_d = next(m for m in marks if m.word == '1.0')
    assert [and_d.time, and_d.label, and_d.fused] == [1.5, '(d)', None]
    doc = alignment()
    out = apply_edits(doc, coalesce_edits({'u': 0, 'w': 1, 'p': 0}, 'next'), S)  # k realised by ae
    assert out['utterances'][0]['words'][1]['phones'][0] == {'phone': 'k', 'deleted': 'person', 'into': 'next'}
    m = next(x for x in doc_view(out).tiers[2].marks if any(i.phone == 'k' for i in x.items))
    # the realiser takes the freed span (a given start)
    ae = out['utterances'][0]['words'][1]['phones'][1]
    assert [ae['start'], ae['start_by']] == [0.81, 'given']
    assert [m.time, m.label] == [0.81, 'k‿']
    back = apply_edits(out, uncoalesce_edits({'u': 0, 'w': 1, 'p': 0}), S)
    assert 'into' not in back['utterances'][0]['words'][1]['phones'][0]
    assert 'not fused' in explain(M.AlignerDocError('x', 'not_coalesced'))
    # fused into the previous phone: drawn at its end, label ‿x
    prev = apply_edits(doc, coalesce_edits({'u': 0, 'w': 1, 'p': 1}, 'prev'), S)  # ae realised by k
    m = next(x for x in doc_view(prev).tiers[2].marks if any(i.phone == 'ae' for i in x.items))
    assert [m.time, m.label, m.fused] == [1.15, '‿ae', 'prev']


def test_marks_share_a_place():
    """Consecutive deleted phones at one place of one word, same fused-ness, share one mark."""
    fused = M.loads((Path(__file__).parent / 'fixtures' / 'mzd' / 'fused.mzd').read_text(encoding='utf-8'))
    out = apply_edits(fused, [{'kind': 'delete', 'path': {'u': 1, 'w': 0, 'p': 1}}], S)  # the n of "and"
    m = [x for x in doc_view(out).tiers[2].marks if x.word == '1.0']
    assert [(x.time, x.label, len(x.items)) for x in m] == [(1.4, '(n d)', 2)]
    assert m[0].title.count('\n') == 1


# ── The document controller ────────────────────────────────────────────────

def test_is_mzd_and_paths(tmp_path):
    assert is_mzd('a.mzd', b'') and is_mzd('a.MZD.gz', b'')
    assert is_mzd('a.txt', b'\x1f\x8b\x08')
    assert is_mzd('a.txt', b'format: "aligner-doc/1"\n')
    assert is_mzd('a', b'{"format": "aligner-doc/1"}')
    assert is_mzd('a', b'format: "other_name-doc/1"\n')
    assert not is_mzd('a.TextGrid', b'File type = "ooTextFile"\n')
    assert mzd_path('x/a.mzd') == 'x/a.mzd'
    assert mzd_path('x/a.mzd.gz') == 'x/a.mzd'
    assert mzd_path('x/a.TextGrid') == 'x/a.mzd'


def test_doc_editor_commit_refuse_undo_and_tiers():
    log = {'show': 0, 'changed': 0, 'msg': [], 'undo': []}
    ed = DocEditor(show=lambda: log.__setitem__('show', log['show'] + 1),
                   changed=lambda: log.__setitem__('changed', log['changed'] + 1),
                   message=log['msg'].append, ask_who=lambda: 'tester',
                   push_undo=lambda d, m: log['undo'].append((d, m)))
    doc = alignment()
    ed.open(doc, 'x.mzd')
    ann = ed.annotations(5.0)
    assert [t.name for t in ann.get_tiers()] == [t.name for t in ed.view.tiers]
    assert ann.get_tier(0).mzd is ed.view.tiers[0]
    assert ed.is_fixed(0, 1) and not ed.is_fixed(0, 2)
    P = tier_of(ed.view, 'phones')
    # refused: nothing changes, the message says why, tiers drawn again
    assert not ed.move([BoundaryRef(P, at(ed.view, 'phones', 0.3))], 0.25)
    assert ed.doc is doc and log['changed'] == 0 and log['msg'][-1].startswith('Not done:')
    assert log['show'] == 1
    # applied: one undo state, the log names the session
    assert ed.text(P, at(ed.view, 'phones', 0.9), 'eh')
    assert log['undo'][-1][0] is doc and log['changed'] == 1
    assert ed.doc['edits'][-1]['who'] == 'tester' and ed.doc['edits'][-1]['tool'] == 'ozen'
    ed.set_doc(log['undo'][-1][0])
    assert ed.doc is doc
    # no name: refused
    ed2 = DocEditor(lambda: None, lambda: None, log['msg'].append, lambda: '', lambda d, m: None)
    ed2.open(alignment())
    assert not ed2.text(P, at(ed2.view, 'phones', 0.9), 'eh')
    assert 'your name' in log['msg'][-1]
