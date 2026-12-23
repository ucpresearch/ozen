"""Redo (Ctrl+Shift+Z / Ctrl+Y) across annotations, data points, audio cut/paste and .mzd documents.

Runs the real MainWindow offscreen on a small recording.  For each action:
do -> undo -> redo gives the state after the action; a new action after an
undo clears redo; the global order holds across subsystems; review rows
follow an undone and a redone move.
"""

import os
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

PyQt6 = pytest.importorskip('PyQt6')
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier

TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1.6
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.6
        intervals: size = 4
        intervals [1]:
            xmin = 0
            xmax = 0.4
            text = ""
        intervals [2]:
            xmin = 0.4
            xmax = 0.8
            text = "one"
        intervals [3]:
            xmin = 0.8
            xmax = 1.2
            text = "two"
        intervals [4]:
            xmin = 1.2
            xmax = 1.6
            text = ""
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1.6
        intervals: size = 4
        intervals [1]:
            xmin = 0
            xmax = 0.4
            text = ""
        intervals [2]:
            xmin = 0.4
            xmax = 0.6
            text = "w"
        intervals [3]:
            xmin = 0.6
            xmax = 1.2
            text = "ah"
        intervals [4]:
            xmin = 1.2
            xmax = 1.6
            text = ""
'''

MZD = '''format: "aligner-doc/1"
recording: "rec"
audio: "rec.wav"
duration: 1.6
times: "aligned"
utterances:
  - text: "one two"
    start: 0.4
    end: 1.2
    times: "given"
    words:
      - word: "one"
        pron: ["w ah"]
        start: 0.4
        end: 0.8
        phones:
          - {phone: "w", start: 0.4, end: 0.6}
          - {phone: "ah", start: 0.6, end: 0.8}
      - word: "two"
        pron: ["t uw"]
        start: 0.8
        end: 1.2
        phones:
          - {phone: "t", start: 0.8, end: 1.0}
          - {phone: "uw", start: 1.0, end: 1.2}
'''


def _write_wav(path: Path, sr: int = 16000, dur: float = 1.6):
    t = np.arange(int(sr * dur)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


@pytest.fixture(scope='module')
def app(tmp_path_factory):
    os.environ['XDG_CONFIG_HOME'] = str(tmp_path_factory.mktemp('cfg'))
    a = QApplication.instance() or QApplication([])
    a.setOrganizationName('OzenTest')
    a.setApplicationName('OzenTest')
    return a


@pytest.fixture
def files(tmp_path):
    _write_wav(tmp_path / 'rec.wav')
    (tmp_path / 'rec.TextGrid').write_text(TEXTGRID)
    (tmp_path / 'rec.mzd').write_text(MZD)
    return tmp_path


@pytest.fixture
def win(app, files):
    from ozen.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    assert w._load_audio_file(str(files / 'rec.wav'))
    w._import_textgrid_file(str(files / 'rec.TextGrid'))
    w._doc._ask_who = lambda: 'tester'
    app.processEvents()
    yield w
    w._is_dirty = False
    w._is_audio_dirty = False
    w._autosave_timer.stop()
    w.close()
    w.deleteLater()
    app.processEvents()


def state(w):
    """Tiers (boundaries, labels), data points, audio samples."""
    tiers = [(t.name, [round(b, 6) for b in t.boundaries],
              [iv.text for iv in t.get_intervals()]) for t in w._annotations.get_tiers()]
    points = sorted((round(p.time, 6), round(p.frequency, 3))
                    for p in w._spectrogram._data_points.points)
    items = sorted(w._spectrogram._data_point_items)
    samples = w._audio_data.samples.copy()
    return tiers, points, items, samples


def same(a, b):
    return (a[0] == b[0] and a[1] == b[1] and len(a[2]) == len(b[2])
            and a[3].shape == b[3].shape and np.array_equal(a[3], b[3]))


def ed(w):
    return w._annotation_editor


def words(w):
    return [t.name for t in w._annotations.get_tiers()].index('words')


# ── The actions ─────────────────────────────────────────────────────────

def add_boundary(w):
    ed(w)._annotations.active_tier_index = words(w)
    ed(w).set_cursor_position(1.0)
    ed(w).add_boundary_at_cursor()


def remove_boundary(w):
    ed(w)._annotations.active_tier_index = words(w)
    ed(w).set_cursor_position(0.79)
    ed(w).remove_nearest_boundary()


def move_boundary(w):
    assert ed(w).move_boundary_to(words(w), 2, 0.85)


def set_text(w):
    e = ed(w)
    e._selected_tier_idx = words(w)
    e._selected_interval_idx = 1
    e._anchor_interval_idx = 1
    e._show_text_editor()
    assert e.is_editing_text()
    e._text_editor.setText('ONE')
    e._hide_text_editor()


def add_point(w):
    w._spectrogram._add_data_point(0.5, 1000.0)


def _quiet(w, f):
    """Set-up outside the undo steps."""
    w._is_undoing = True
    try:
        f()
    finally:
        w._is_undoing = False


def _prepare_points(w):
    _quiet(w, lambda: (w._spectrogram._add_data_point(0.5, 1000.0),
                       w._spectrogram._add_data_point(1.3, 1200.0)))


def remove_point(w):
    pid = w._spectrogram._data_points.points[0].id
    w._spectrogram._remove_data_point(pid)


remove_point.prepare = _prepare_points


def move_point(w):
    sp = w._spectrogram
    p = sp._data_points.points[0]
    sp._data_points.move_point(p.id, 0.7, 1500.0)
    sp._data_point_items[p.id].set_position(0.7, 1500.0)
    sp.point_moved.emit(p)


move_point.prepare = _prepare_points


def cut(w):
    w._waveform.set_selection(0.45, 0.65)
    w._do_cut()


cut.prepare = _prepare_points       # one dropped by the cut, one shifted by it


def paste(w):
    w._waveform.set_cursor_position(1.0)
    w._do_paste()


def _prepare_paste(w):
    _prepare_points(w)
    w._waveform.set_selection(0.45, 0.65)
    w._do_cut()
    w._global_undo_stack.clear()        # the paste is the step under test
    w._audio_undo_stack.clear()


paste.prepare = _prepare_paste

ACTIONS = [add_boundary, remove_boundary, move_boundary, set_text,
           add_point, remove_point, move_point, cut, paste]


def prepare(w, action):
    if hasattr(action, 'prepare'):
        action.prepare(w)
        w._spectrogram._data_points._undo_stack.clear()


@pytest.mark.parametrize('action', ACTIONS, ids=lambda f: f.__name__)
def test_do_undo_redo_gives_the_state_after_the_action(win, action):
    prepare(win, action)
    before = state(win)
    action(win)
    after = state(win)
    assert not same(before, after), 'the action changed nothing'
    win._global_undo()
    if action is not remove_boundary:   # (undo doesn't bring back the removed label)
        assert same(state(win), before)
    assert win._global_redo_stack
    win._global_redo()
    assert same(state(win), after)
    assert not win._global_redo_stack
    # and once more round
    win._global_undo()
    win._global_redo()
    assert same(state(win), after)


@pytest.mark.parametrize('action', ACTIONS, ids=lambda f: f.__name__)
def test_a_new_action_after_undo_clears_redo(win, action):
    prepare(win, action)
    action(win)
    win._global_undo()
    assert win._global_redo_stack
    # a new action in another subsystem
    if action in (add_point, remove_point, move_point):
        add_boundary(win)
    else:
        win._spectrogram._add_data_point(1.4, 800.0)
    assert not win._global_redo_stack
    assert not win._audio_redo_stack
    assert not ed(win).can_redo()
    assert not win._spectrogram._data_points._redo_stack
    s = state(win)
    win._global_redo()
    assert same(state(win), s)


def test_cross_subsystem_order(win):
    s0 = state(win)
    add_boundary(win)
    s1 = state(win)
    add_point(win)
    s2 = state(win)
    win._global_undo()
    assert same(state(win), s1)
    win._global_undo()
    assert same(state(win), s0)
    win._global_redo()
    assert same(state(win), s1)
    win._global_redo()
    assert same(state(win), s2)
    win._global_redo()            # nothing left
    assert same(state(win), s2)


def test_keys_ctrl_shift_z_and_ctrl_y(win, app):
    from PyQt6.QtTest import QTest
    s0 = state(win)
    add_boundary(win)
    s1 = state(win)
    target = win._spectrogram
    QTest.keyClick(target, Qt.Key.Key_Z, CTRL)
    assert same(state(win), s0)
    QTest.keyClick(target, Qt.Key.Key_Z, CTRL | SHIFT)
    assert same(state(win), s1)
    QTest.keyClick(target, Qt.Key.Key_Z, CTRL)
    assert same(state(win), s0)
    QTest.keyClick(target, Qt.Key.Key_Y, CTRL)
    assert same(state(win), s1)


def test_edit_menu_undo_redo_enabled(win):
    win._update_edit_menu()
    assert not win._undo_action.isEnabled() and not win._redo_action.isEnabled()
    add_point(win)
    win._update_edit_menu()
    assert win._undo_action.isEnabled() and not win._redo_action.isEnabled()
    win._undo_action.trigger()
    win._update_edit_menu()
    assert not win._undo_action.isEnabled() and win._redo_action.isEnabled()
    win._redo_action.trigger()
    assert len(win._spectrogram._data_points.points) == 1


def test_loading_or_opening_a_document_clears_redo(win, files):
    add_boundary(win)
    win._global_undo()
    assert win._global_redo_stack
    win._import_textgrid_file(str(files / 'rec.mzd'))
    assert win._doc.active()
    assert not win._global_redo_stack and not ed(win).can_redo()
    add_point(win)
    win._global_undo()
    assert win._global_redo_stack
    assert win._load_audio_file(str(files / 'rec.wav'))
    assert not win._global_redo_stack
    assert not win._spectrogram._data_points._redo_stack


def test_mzd_edit_undo_redo_same_document(win, files):
    from ozen.mzd import mzd_core as M
    win._import_textgrid_file(str(files / 'rec.mzd'))
    assert win._doc.active()
    moves = []
    ed(win).boundaries_moved.connect(lambda names, frm, to: moves.append((tuple(names), frm, to)))
    before = M.dumps(win._doc.doc)
    w_idx = words(win)
    assert ed(win).move_boundary_to(w_idx, 2, 0.85)      # "one"|"two" (and the phones' edge)
    after = M.dumps(win._doc.doc)
    assert after != before
    win._global_undo()
    assert M.dumps(win._doc.doc) == before
    win._global_redo()
    assert M.dumps(win._doc.doc) == after
    # the tiers are drawn from the redone document
    assert any(abs(b - 0.85) < 1e-9 for b in win._annotations.get_tier(w_idx).boundaries)
    # forwards, backwards, forwards (rows follow each)
    assert [m[1:] for m in moves] == [(0.8, 0.85), (0.85, 0.8), (0.8, 0.85)]
    # a label edit too
    set_text(win)
    labelled = M.dumps(win._doc.doc)
    assert labelled != after
    win._global_undo()
    assert M.dumps(win._doc.doc) == after
    win._global_redo()
    assert M.dumps(win._doc.doc) == labelled


def test_review_rows_follow_undo_and_redo(win, files, app):
    (files / 'review.tsv').write_text(
        'audio\ttier\tstart\tend\tword\nrec.wav\twords\t0.4\t0.8\tone\n')
    assert win.open_review_table(str(files / 'review.tsv'))
    for _ in range(50):
        app.processEvents()
    panel = win._review_panel
    s = panel.session
    assert s is not None and panel._current_key() is not None
    w_idx = words(win)
    assert ed(win).move_boundary_to(w_idx, 2, 0.85)
    assert s.bounds[0] == pytest.approx((0.4, 0.85))
    win._global_undo()
    assert s.bounds[0] == pytest.approx((0.4, 0.8))
    win._global_redo()
    assert s.bounds[0] == pytest.approx((0.4, 0.85))
    panel._dirty = False


def test_audio_cut_before_a_document_is_not_undone_under_it(win, files):
    n = len(win._audio_data.samples)
    win._waveform.set_selection(0.45, 0.65)
    win._do_cut()
    assert len(win._audio_data.samples) < n
    win._import_textgrid_file(str(files / 'rec.mzd'))
    assert win._doc.active()
    view_before = [[(i.start, i.end, i.text) for i in t.get_intervals()] for t in win._annotations.get_tiers()]
    win._global_undo()
    # the audio stays cut: restoring it would shift the recording under the document's times
    assert len(win._audio_data.samples) < n
    assert [[(i.start, i.end, i.text) for i in t.get_intervals()] for t in win._annotations.get_tiers()] == view_before
