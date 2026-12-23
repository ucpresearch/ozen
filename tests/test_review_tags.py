"""Review spec v3: a flags / tags column shows as badges and filters rows (REVIEW_SPEC §3)."""

import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import Qt  # noqa: E402

from tests.test_redo import app, files, win  # noqa: E402,F401  (fixtures)


def test_tags_filter_and_badges(win, files, app):
    (files / 'review.tsv').write_text(
        'audio\ttier\tstart\tend\tword\tflags\tfit_check\n'
        'rec.wav\twords\t0.4\t0.8\tone\tlow_fit,moved\tyes\n'
        'rec.wav\twords\t0.8\t1.2\ttwo\t\tno\n')
    assert win.open_review_table(str(files / 'review.tsv'))
    for _ in range(50):
        app.processEvents()
    panel = win._review_panel
    s = panel.session
    assert [r.tags for r in s.rows] == [['low_fit', 'moved'], []]
    f = panel._flag_filter
    items = [f.itemText(k) for k in range(f.count())]
    assert items[-2:] == ['Tag: low_fit (1)', 'Tag: moved (1)']
    f.setCurrentIndex(f.findData('tag:low_fit'))
    assert panel._model.order == [0]
    tags_col = s.roles.roles['tags'] + 2
    assert panel._model.data(panel._model.index(0, tags_col)) == '[low_fit]  [moved]'
    assert panel._model.data(panel._model.index(0, tags_col), Qt.ItemDataRole.BackgroundRole) is not None
    f.setCurrentIndex(0)
    assert panel._model.order == [0, 1]
    panel.open_row(0)
    for _ in range(20):
        app.processEvents()
    assert 'low_fit' in panel._detail_head.text()
