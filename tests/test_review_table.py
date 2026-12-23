"""Review mode table rules, from the vectors shared with ozen-web
(ozen/review/review_cases.json)."""

import json
from pathlib import Path

import pytest

from ozen.review import boundaries as rb
from ozen.review import table as rt

CASES = json.loads((Path(rt.__file__).with_name('review_cases.json')).read_text(encoding='utf-8'))


def _ids(group):
    return [c['name'] for c in CASES[group]]


@pytest.mark.parametrize('c', CASES['parse'], ids=_ids('parse'))
def test_parse(c):
    if 'error' in c:
        with pytest.raises(ValueError, match=c['error']):
            rt.parse_table(c['text'], c.get('file'))
        return
    t = rt.parse_table(c['text'], c.get('file'))
    assert t.headers == c['headers']
    assert t.rows == c['rows']
    assert t.delimiter == c['delimiter']
    assert t.comments == c.get('comments', [])


@pytest.mark.parametrize('c', CASES['roles'], ids=_ids('roles'))
def test_roles(c):
    if 'error' in c:
        with pytest.raises(ValueError, match=c['error']):
            rt.detect_roles(c['headers'])
        return
    r = rt.detect_roles(c['headers'])
    assert r.roles == c['roles']
    assert r.values == c['values']
    assert r.review == c.get('review', {})
    if 'measures' in c:
        assert r.measures == c['measures']


@pytest.mark.parametrize('c', CASES['rows'], ids=_ids('rows'))
def test_rows(c):
    row = rt.read_row(c['cells'], rt.detect_roles(c['headers']))
    assert (row.time, row.start, row.end, row.valid) == (c['time'], c['start'], c['end'], c['valid'])
    assert row.flag == c.get('flag', '')
    assert row.review_time == c.get('review_time')
    if 'measures' in c:
        assert row.measures == c['measures']
    if 'tier' in c:
        assert row.tier == c['tier']
    if 'tags' in c:
        assert row.tags == c['tags']
    if 'review_bounds' in c:
        assert row.review_bounds == (tuple(c['review_bounds']) if c['review_bounds'] else None)


@pytest.mark.parametrize('c', CASES['pairing'], ids=_ids('pairing'))
def test_pairing(c):
    r = rt.detect_roles(c['headers'])
    pairs = rt.pair_columns(c['headers'], r.values, c['registry'])
    assert {str(k): v for k, v in pairs.items()} == c['pairs']


@pytest.mark.parametrize('c', CASES['resolve'], ids=_ids('resolve'))
def test_resolve(c):
    exists = (lambda p: p in c['exists']) if 'exists' in c else None
    res = rt.resolve_ref(c['ref'], base=c.get('base'), pool=c['pool'], exists=exists,
                         pool_base=c.get('pool_base'))
    expected = c['result']
    assert res.status == expected['status']
    assert res.path == expected.get('path')
    assert res.candidates == expected.get('candidates', [])


@pytest.mark.parametrize('c', CASES['companion'], ids=_ids('companion'))
def test_companion(c):
    assert rt.companion_textgrid(c['audio'], c['pool']) == c['result']


@pytest.mark.parametrize('c', CASES['window'], ids=_ids('window'))
def test_window(c):
    v = rt.row_view(c['time'], c['start'], c['end'], c['duration'])
    assert v.window == pytest.approx(tuple(c['window']))
    assert v.cursor == pytest.approx(c['cursor'])
    assert v.selection == (tuple(c['selection']) if c['selection'] else None)


@pytest.mark.parametrize('c', CASES['write'], ids=_ids('write'))
def test_write(c):
    reviews = [{**r, 'bounds': tuple(r['bounds'])} if r.get('bounds') else r for r in c['reviews']]
    assert rt.write_table(rt.parse_table(c['text'], c.get('file')), reviews, c.get('measure_columns', [])) == c['output']


def test_companion_on_disk(tmp_path):
    (tmp_path / 'a.wav').write_bytes(b'')
    (tmp_path / 'A.textgrid').write_text('')
    assert rt.companion_textgrid_on_disk(str(tmp_path / 'a.wav')) == str(tmp_path / 'A.textgrid')


def test_sidecar_path():
    assert rt.sidecar_path('/x/rows.csv') == Path('/x/rows.review.csv')


def test_spec_copies_identical():
    """The three shared files match ozen-web's copies when that checkout sits beside this one."""
    web = Path(__file__).resolve().parents[2] / 'ozen-web' / 'src' / 'lib' / 'review'
    if not web.is_dir():
        pytest.skip('no ozen-web checkout beside ozen')
    here = Path(rt.__file__).parent
    for name in ('review.json', 'review_cases.json', 'REVIEW_SPEC.md'):
        assert (here / name).read_bytes() == (web / name).read_bytes(), name


@pytest.mark.parametrize('c', CASES['folder'], ids=_ids('folder'))
def test_folder(c):
    if 'error' in c:
        with pytest.raises(ValueError, match=c['error']):
            rt.pick_table(c['files'])
        return
    pick = rt.pick_table(c['files'])
    assert pick.table == c.get('table')
    assert pick.choose == c.get('choose', [])


# ── §10 boundaries: tiers as [start, end, text] in the vectors ──────────

B = CASES['boundaries']
FIXTURE = [rb.BTier(t['name'], t['type'], tuple(tuple(iv) for iv in t['intervals'])) for t in B['tiers']]


def _bid(group):
    return [c['name'] for c in B[group]]


def _ref(d):
    return rb.BoundaryRef(d['tier'], d['index'])


@pytest.mark.parametrize('c', B['find_tier'], ids=_bid('find_tier'))
def test_boundaries_find_tier(c):
    assert rb.find_tier(FIXTURE, c['tier']) == c['result']


@pytest.mark.parametrize('c', B['find'], ids=_bid('find'))
def test_boundaries_find(c):
    got = rb.find_interval(FIXTURE, c['tier'], c['start'], c['end'])
    assert got == (_ref(c['result']) if c['result'] else None)


@pytest.mark.parametrize('c', B['linked'], ids=_bid('linked'))
def test_boundaries_linked(c):
    assert rb.linked_boundaries(FIXTURE, _ref(c['boundary'])) == [_ref(r) for r in c['result']]


@pytest.mark.parametrize('c', B['move'], ids=_bid('move'))
def test_boundaries_move(c):
    out = rb.move_boundaries(FIXTURE, [_ref(b) for b in c['boundaries']], c['to'])
    if c['result'] is None:
        assert out is None
        return
    assert [[[s, e] for s, e, _ in t.intervals] for t in out] == c['result']
    assert [[x for _, _, x in t.intervals] for t in out] == [[x for _, _, x in t.intervals] for t in FIXTURE]
    assert FIXTURE[0].intervals[2][0] == 1.0, 'input untouched'


@pytest.mark.parametrize('c', B['follow'], ids=_bid('follow'))
def test_boundaries_follow(c):
    out = rb.follow_move(tuple(c['row']), c['tier'], c['moved'], c['from'], c['to'])
    assert out == (tuple(c['result']) if c['result'] else None)


def test_tiers_of_annotation_set():
    """Desktop boundary k is ``Tier.boundaries[k - 1]``."""
    from ozen.annotation.tier import AnnotationSet
    a = AnnotationSet(2.0)
    w = a.add_tier('words')
    w.add_boundary(0.5)
    w.set_interval_text(1, 'hi')
    tiers = rb.tiers_of(a)
    assert tiers == [rb.BTier('words', 'interval', ((0.0, 0.5, ''), (0.5, 2.0, 'hi')))]
    assert rb.boundary_time(tiers, rb.BoundaryRef(0, 1)) == w.boundaries[0]
