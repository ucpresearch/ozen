"""Review mode session: files on disk, roles override, order, sidecar."""

from pathlib import Path

import pytest

from ozen.review import session as rs


def _table(tmp_path, text, name='rows.csv'):
    p = tmp_path / name
    p.write_text(text, encoding='utf-8')
    return p


def test_files_resolve_beside_table_with_companion(tmp_path):
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'a.wav').write_bytes(b'')
    (tmp_path / 'sub' / 'a.TextGrid').write_text('')
    p = _table(tmp_path, 'file,time,F1\nsub/a.wav,0.5,500\nnope.wav,0.2,400\n')
    s = rs.ReviewSession(str(p), registry_columns=['F1'])
    f = s.files_for_row(0)
    assert Path(f.audio) == tmp_path / 'sub' / 'a.wav'
    assert Path(f.textgrid) == tmp_path / 'sub' / 'a.TextGrid'
    assert 'not found' in s.files_for_row(1).error
    assert s.pairs == {2: 'F1'}


def test_added_folder_is_searched(tmp_path):
    other = tmp_path / 'elsewhere' / 'spk1'
    other.mkdir(parents=True)
    (other / 'b.wav').write_bytes(b'')
    (tmp_path / 'tables').mkdir()
    p = _table(tmp_path / 'tables', 'audio\ttime\n/old/machine/spk1/b.wav\t1\n', 'rows.tsv')
    s = rs.ReviewSession(str(p))
    assert s.files_for_row(0).error
    assert s.add_folder(str(tmp_path / 'elsewhere')) == 1
    assert Path(s.files_for_row(0).audio) == other / 'b.wav'


def test_table_folder_is_searched_for_paths_from_another_machine(tmp_path):
    spk = tmp_path / 'corpus' / 'spk1'
    spk.mkdir(parents=True)
    (spk / 'b.wav').write_bytes(b'')
    (spk / 'b.TextGrid').write_text('')
    deep = tmp_path / '1' / '2' / '3' / '4'
    deep.mkdir(parents=True)
    (deep / 'c.wav').write_bytes(b'')
    p = _table(tmp_path, 'audio,time\n/home/lab/corpus/spk1/b.wav,1\nC:\\data\\c.wav,1\n')
    s = rs.ReviewSession(str(p))
    f = s.files_for_row(0)
    assert (Path(f.audio), Path(f.textgrid)) == (spk / 'b.wav', spk / 'b.TextGrid')
    assert s.files_for_row(1).error          # deeper than TABLE_DIR_DEPTH


def test_partial_ozen_values_export(tmp_path):
    p = _table(tmp_path, 'time,F1\n0.1,500\n0.2,600\n0.3,700\n')
    s = rs.ReviewSession(str(p))
    s.measures[1] = {'time': '0.2000', 'Pitch': '', 'F1': '612'}
    assert s.output_text(['Pitch', 'F1']) == (
        'time,F1,review_flag,review_comment,ozen_time,ozen_Pitch,ozen_F1\n'
        '0.1,500,,,,,\n'
        '0.2,600,,,0.2000,,612\n'
        '0.3,700,,,,,\n')


def test_roles_override_when_no_time_column(tmp_path):
    p = _table(tmp_path, 'wav,when,F1\na.wav,0.5,500\n')
    with pytest.raises(rs.ReviewError):
        rs.ReviewSession(str(p))
    s = rs.ReviewSession(str(p), roles={'time': 1})
    assert s.roles.roles == {'audio': 0, 'time': 1}
    assert s.rows[0].time == 0.5
    assert s.roles.values == [2]


def test_visible_order_filter_search_sort(tmp_path):
    p = _table(tmp_path, 'time,label,F1\n0.1,a,500\n0.2,i,NA\n0.3,u,300\n0.4,a,700\n')
    s = rs.ReviewSession(str(p))
    s.toggle_flag(1, 'bad')
    assert rs.visible_order(s, None, '', None, False) == [0, 1, 2, 3]
    assert rs.visible_order(s, '', '', None, False) == [0, 2, 3]
    assert rs.visible_order(s, 'bad', '', None, False) == [1]
    assert rs.visible_order(s, None, 'U', None, False) == [2]
    assert rs.visible_order(s, None, '', 2, False) == [2, 0, 3, 1]     # NA last
    assert rs.visible_order(s, None, '', 2, True) == [3, 0, 2, 1]
    assert rs.visible_order(s, None, '', 1, False) == [0, 3, 1, 2]     # ties keep row order


def test_save_sidecar_and_resume(tmp_path):
    p = _table(tmp_path, 'time,F1\n0.1,500\n0.2,600\n')
    s = rs.ReviewSession(str(p))
    assert s.output_path == tmp_path / 'rows.review.csv'
    s.toggle_flag(0, 'ok')
    s.set_comment(1, 'too\nhigh')
    s.set_review_time(1, 0.25)
    s.measures[1] = {'time': '0.2500', 'F1': '612'}
    out = s.save(['Pitch', 'F1'])
    assert out.read_text() == (
        'time,F1,review_flag,review_comment,review_time,ozen_time,ozen_F1\n'
        '0.1,500,ok,,,,\n'
        '0.2,600,,too high,0.2500,0.2500,612\n')
    assert p.read_text() == 'time,F1\n0.1,500\n0.2,600\n'     # input untouched
    again = rs.ReviewSession(str(out))
    assert again.output_path == out                          # a review file is written in place
    assert [r.flag for r in again.rows] == ['ok', '']
    assert again.rows[1].review_time == 0.25
    assert again.measures[1] == {'time': '0.2500', 'F1': '612'}
    # toggling a flag twice clears it
    again.toggle_flag(0, 'ok')
    assert again.rows[0].flag == ''


def test_detected_roles_without_time_column():
    assert rs.detected_roles(['file', 't_mid', 'word', 'F1']) == {'audio': 0, 'label': 2}


def test_given_pool_skips_the_folder_walk(tmp_path, monkeypatch):
    p = _table(tmp_path, 'audio,time\nx.wav,1\n')
    monkeypatch.setattr(rs.ReviewSession, 'add_folder',
                        lambda *a, **k: pytest.fail('walked the folder again'))
    s = rs.ReviewSession(str(p), pool=['/data/x.wav'])
    assert s.pool == ['/data/x.wav'] and not s.saved


def test_saved_flag(tmp_path):
    s = rs.ReviewSession(str(_table(tmp_path, 'time\n1\n')))
    assert not s.saved
    s.save([])
    assert s.saved


def test_table_in_folder_and_its_files(tmp_path):
    deep = tmp_path / 'a' / 'b' / 'c' / 'd'
    deep.mkdir(parents=True)
    (deep / 'x.wav').write_bytes(b'')
    (tmp_path / 'review.csv').write_text('audio,time\nx.wav,1\n')
    (tmp_path / 'review.review.csv').write_text('')
    (tmp_path / 'other.csv').write_text('')
    pick = rs.table_in_folder(str(tmp_path))
    assert pick.table == str(tmp_path / 'review.csv') and pick.choose == []
    # the whole folder is searched, deeper than the table-folder walk
    s = rs.ReviewSession(pick.table, pool=rs.folder_files(str(tmp_path)))
    assert Path(s.files_for_row(0).audio) == deep / 'x.wav'
    (tmp_path / 'review.csv').unlink()
    assert rs.table_in_folder(str(tmp_path)).choose == [str(tmp_path / n) for n in ('other.csv', 'review.review.csv')]
    with pytest.raises(rs.ReviewError, match='no table'):
        rs.table_in_folder(str(deep))


# ── Boundary review (REVIEW_SPEC §10) ──────────────────────────────────

def test_rows_follow_a_move_on_their_recording_only(tmp_path):
    from ozen.review import boundaries as rb
    for n in ('a.wav', 'b.wav'):
        (tmp_path / n).write_bytes(b'')
    p = _table(tmp_path, 'audio,tier,start,end\n'
                         'a.wav,words,0.5,1.0\na.wav,words,1.0,1.6\n'
                         'a.wav,phones,1.0004,1.3\nb.wav,words,0.5,1.0\na.wav,,0.5,1.0\n')
    s = rs.ReviewSession(str(p))
    tiers = [rb.BTier('words', 'interval', ((0, .5, ''), (.5, 1.05, 'x'), (1.05, 1.6, 'y'), (1.6, 2, ''))),
             rb.BTier('phones', 'interval', ((0, 1.05, ''), (1.05, 1.3, 'W'), (1.3, 2, '')))]
    key = s.row_key(0)
    assert s.follow_move(['words', 'phones'], 1.0, 1.05, tiers, key) == [0, 1, 2]
    assert s.bounds[:4] == [(0.5, 1.05), (1.05, 1.6), (1.05, 1.3), None]
    assert s.row_interval(1, tiers) == rb.BoundaryRef(0, 2)
    out = s.output_text([]).splitlines()
    assert out[0].endswith('review_start,review_end')
    assert out[1].endswith('0.500000,1.050000') and out[4].endswith(',,')


def test_textgrid_sidecar():
    assert rs.textgrid_sidecar('/x/a.wav', '/y/a.TextGrid') == Path('/y/a.review.TextGrid')
    assert rs.textgrid_sidecar('/x/a.wav', None) == Path('/x/a.review.TextGrid')
    assert rs.textgrid_sidecar(None, None) is None
    # a .mzd document stays one (REVIEW_SPEC §12)
    assert rs.textgrid_sidecar('/x/a.wav', '/y/a.mzd') == Path('/y/a.review.mzd')
    assert rs.textgrid_sidecar('/x/a.wav', '/y/a.MZD.gz') == Path('/y/a.review.mzd')
    assert rs.textgrid_sidecar('/x/a.wav', None, mzd=True) == Path('/x/a.review.mzd')
