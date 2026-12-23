"""Review mode panel (REVIEW_SPEC.md): step through a results table's rows.

Docked under the displays.  Shows the table's rows (filterable, sortable),
the open row's values next to Ozen's own at the row's time, its flag and
comment, and keeps the sidecar ``<stem>.review.<ext>`` written as you go.

Keys (review mode, never while a text field has focus): PageDown / ] next,
PageUp / [ previous, O / B / U flag, C comment, T measure at the cursor,
S / E move the row's interval's start / end boundary to the cursor.
"Next" follows the filtered, sorted order.  "Add Ozen's values" records
Ozen's values at each open row (written as ``ozen_*`` columns); "Measure
all" walks the rows shown.

Boundary review (REVIEW_SPEC §10): a row with a ``tier`` names an interval
of its TextGrid.  Moving boundaries in the editor (a drag, or S / E) moves
the rows that share them (``review_start`` / ``review_end``, the "Reviewed"
column).  A recording whose tiers were edited is written, with the review,
to ``<TextGrid stem>.review.TextGrid`` (a .mzd document to
``<stem>.review.mzd``, REVIEW_SPEC §12; never over the input) and reopened
from there when its rows are opened again (also after resuming).

The panel drives ``MainWindow`` through a few ``review_*`` methods there
(load a recording, show a view, cursor, whether analysis is still running).
"""

from __future__ import annotations

import os
import time as _time
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QAbstractTableModel, QEvent, QModelIndex, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QKeyEvent
from PyQt6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QTableView, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
    QApplication,
)

from ..annotation.textgrid import write_textgrid
from ..review import boundaries as rb
from ..review import table as rt
from ..review.session import (
    ReviewError, ReviewSession, detected_roles, label_of, short_name, textgrid_sidecar,
    visible_order,
)
from ..visualization import overlays as overlay_registry

#: A frame further than this from the measurement time counts as no analysis yet.
MAX_FRAME_GAP_S = 0.02
#: Measure all: how long to wait for one row's analysis before moving on.
MEASURE_ROW_TIMEOUT_S = 30.0
AUTOSAVE_DELAY_MS = 500

FLAG_COLORS = {
    'ok': QColor(200, 235, 200),
    'bad': QColor(245, 200, 200),
    'unsure': QColor(250, 235, 180),
}

ROLE_LABELS = [
    ('audio', 'Audio file'), ('textgrid', 'TextGrid'), ('tier', 'Tier'), ('time', 'Time'),
    ('start', 'Start'), ('end', 'End'), ('label', 'Label'), ('id', 'Id'), ('tags', 'Tags'),
]

TAG_COLOR = QColor(250, 225, 180)


def registry_columns() -> list[str]:
    """Registry columns a table's values can pair with: those this build can measure."""
    return [c for s in overlay_registry.all_overlays() for c in s.columns]


def registry_order() -> list[str]:
    return [c for s in overlay_registry.all_overlays() for c in s.columns]


def _decimals(column: str) -> int:
    base = column[:-7] if column.endswith('_smooth') else column
    for s in overlay_registry.all_overlays():
        if base in s.columns:
            return s.decimals
    return 1


def overlay_for_column(column: str):
    """``(spec, field index)`` of the overlay drawing a registry column, or None."""
    for s in overlay_registry.all_overlays():
        if column in s.columns:
            return s, s.columns.index(column)
    return None


def _nearest_frame(features, t: float) -> Optional[int]:
    times = getattr(features, 'times', None)
    if times is None or len(times) == 0:
        return None
    i = int(np.searchsorted(times, t))
    i = min(i, len(times) - 1)
    if i > 0 and abs(times[i - 1] - t) < abs(times[i] - t):
        i -= 1
    return i if abs(times[i] - t) <= MAX_FRAME_GAP_S else None


def _is_text_input(w: Optional[QWidget]) -> bool:
    if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
        return True
    return isinstance(w, QComboBox) and w.isEditable()


def _key_name(event: QKeyEvent) -> str:
    """The event's key as review.json names it ('PageDown', ']', 'O', ...)."""
    key = event.key()
    if key == Qt.Key.Key_PageDown:
        return 'PageDown'
    if key == Qt.Key.Key_PageUp:
        return 'PageUp'
    return event.text().upper()


# ── Rows table ───────────────────────────────────────────────────────────

class _RowsModel(QAbstractTableModel):
    """The table's rows in display order: #, Flag, the table's columns, Comment,
    Reviewed (boundary review), Ozen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session: Optional[ReviewSession] = None
        self.order: list[int] = []
        self.current = -1
        self.sort_col: Optional[int] = None
        self.descending = False
        self.reviewed = False       # the Reviewed column is shown

    def reset(self, session: Optional[ReviewSession], order: list[int]):
        self.beginResetModel()
        self.session = session
        self.order = order
        self.reviewed = session is not None and (
            session.has_tier_column or any(b is not None for b in session.bounds))
        self.endResetModel()

    def _ozen_col(self) -> int:
        return len(self.session.table.headers) + 3 + int(self.reviewed)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QModelIndex()):
        if parent.isValid() or self.session is None:
            return 0
        return len(self.session.table.headers) + 4 + int(self.reviewed)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if self.session is None or orientation != Qt.Orientation.Horizontal:
            return None
        headers = self.session.table.headers
        n = len(headers)
        if role == Qt.ItemDataRole.DisplayRole:
            if section == 0:
                return '#'
            if section == 1:
                return 'Flag'
            if section == n + 2:
                return 'Comment'
            if section == self._ozen_col():
                return 'Ozen'
            if self.reviewed and section == n + 3:
                return 'Reviewed'
            col = section - 2
            arrow = ''
            if self.sort_col == col:
                arrow = ' ▼' if self.descending else ' ▲'
            return headers[col] + arrow
        if role == Qt.ItemDataRole.ToolTipRole:
            if 2 <= section < n + 2:
                col = section - 2
                pair = self.session.pairs.get(col)
                tip = f'Sort by {headers[col]}'
                return tip + (f" (compared with Ozen's {pair})" if pair else '')
            if section == self._ozen_col():
                return "✓ Ozen's values recorded · ⇄ measurement time moved"
            if self.reviewed and section == n + 3:
                return "The row's interval after review (review_start – review_end)"
        if role == Qt.ItemDataRole.FontRole and 2 <= section < n + 2 and (section - 2) in self.session.pairs:
            f = QFont()
            f.setBold(True)
            return f
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if self.session is None or not index.isValid():
            return None
        s = self.session
        i = self.order[index.row()]
        row = s.rows[i]
        n = len(s.table.headers)
        c = index.column()
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if c == 0:
                return str(i + 1)
            if c == 1:
                return row.flag
            if c == n + 2:
                return row.comment
            if self.reviewed and c == n + 3:
                b = s.bounds[i]
                return f'{b[0]:.3f}–{b[1]:.3f}' if b is not None else ''
            if c == self._ozen_col():
                if role == Qt.ItemDataRole.ToolTipRole:
                    m = s.measures[i]
                    return ', '.join(f'{k} {v}' for k, v in m.items()) if m else None
                return ('✓' if s.measures[i] else '') + (' ⇄' if row.review_time is not None else '')
            if c - 2 == s.roles.roles.get('tags') and role == Qt.ItemDataRole.DisplayRole:
                return '  '.join(f'[{t}]' for t in row.tags)
            return s.table.rows[i][c - 2]
        if role == Qt.ItemDataRole.BackgroundRole and c == 1 and row.flag in FLAG_COLORS:
            return QBrush(FLAG_COLORS[row.flag])
        if role == Qt.ItemDataRole.BackgroundRole and row.tags and c - 2 == s.roles.roles.get('tags'):
            return QBrush(TAG_COLOR)
        if role == Qt.ItemDataRole.ForegroundRole and not row.valid:
            return QBrush(QColor(150, 150, 150))
        if role == Qt.ItemDataRole.FontRole and i == self.current:
            f = QFont()
            f.setBold(True)
            return f
        return None

    def refresh_row(self, i: int):
        if i in self.order:
            r = self.order.index(i)
            self.dataChanged.emit(self.index(r, 0), self.index(r, self.columnCount() - 1))


# ── Column roles dialog ──────────────────────────────────────────────────

class ColumnsDialog(QDialog):
    """Which column is the audio file, the time, ... (detection is only a default)."""

    def __init__(self, headers: list[str], roles: dict[str, int], parent=None, note: str = ''):
        super().__init__(parent)
        self.setWindowTitle('Review: table columns')
        layout = QVBoxLayout(self)
        if note:
            msg = QLabel(note)
            msg.setWordWrap(True)
            layout.addWidget(msg)
        form = QFormLayout()
        self._combos: dict[str, QComboBox] = {}
        for role, label in ROLE_LABELS:
            combo = QComboBox()
            combo.addItem('(none)', None)
            for i, h in enumerate(headers):
                combo.addItem(h or f'(column {i + 1})', i)
            if role in roles:
                combo.setCurrentIndex(roles[role] + 1)
            form.addRow(label + ':', combo)
            self._combos[role] = combo
        layout.addLayout(form)
        hint = QLabel('Needs a time column, or start and end columns.')
        hint.setStyleSheet('color: gray;')
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def chosen(self) -> dict[str, Optional[int]]:
        return {role: combo.currentData() for role, combo in self._combos.items()}


# ── The panel ────────────────────────────────────────────────────────────

class ReviewPanel(QWidget):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._win = window
        self.session: Optional[ReviewSession] = None
        self.index = -1               # the open row, or -1
        self._ready_row = -1          # the row whose recording and view are set
        self._loaded_key: Optional[tuple] = None
        self._capture_seq: dict[int, int] = {}
        self._measuring: Optional[dict] = None
        self._dirty = False

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(AUTOSAVE_DELAY_MS)
        self._autosave_timer.timeout.connect(self.save)
        self._measure_timer = QTimer(self)
        self._measure_timer.setInterval(100)
        self._measure_timer.timeout.connect(self._measure_tick)

        #: The recording whose tiers changed since they were last written
        self._edited_key = None

        self._build()
        window._spectrogram.display_changed.connect(self._on_display_changed)
        window._annotation_editor.boundaries_moved.connect(self._on_boundaries_moved)

    # ── Layout ───────────────────────────────────────────────────────────

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 2, 4, 2)
        outer.setSpacing(3)

        bar = QHBoxLayout()
        self._name_label = QLabel()
        f = self._name_label.font()
        f.setBold(True)
        self._name_label.setFont(f)
        bar.addWidget(self._name_label)
        self._count_label = QLabel()
        bar.addWidget(self._count_label)
        self._folder_btn = QPushButton('Add folder…')
        self._folder_btn.setToolTip('Also look for the audio and TextGrid files in this folder (and its subfolders)')
        self._folder_btn.clicked.connect(self._add_folder)
        bar.addWidget(self._folder_btn)
        bar.addSpacing(10)

        prev_btn = QPushButton('◀')
        prev_btn.setToolTip('Previous row (PageUp or [)')
        prev_btn.clicked.connect(lambda: self.step(-1))
        next_btn = QPushButton('▶')
        next_btn.setToolTip('Next row (PageDown or ])')
        next_btn.clicked.connect(lambda: self.step(1))
        for b in (prev_btn, next_btn):
            b.setFixedWidth(32)
            bar.addWidget(b)

        self._flag_buttons: dict[str, QPushButton] = {}
        for fl in rt.FLAGS:
            b = QPushButton(fl['label'])
            b.setCheckable(True)
            b.setToolTip(f"{fl['label']} ({fl['key']}); again to clear")
            b.clicked.connect(lambda _=False, v=fl['value']: self.toggle_flag(v))
            color = FLAG_COLORS.get(fl['value'])
            if color is not None:
                b.setStyleSheet(f'QPushButton:checked {{ background: {color.name()}; '
                                f'border: 1px solid {color.darker(140).name()}; }}')
            bar.addWidget(b)
            self._flag_buttons[fl['value']] = b

        self._comment = QLineEdit()
        self._comment.setPlaceholderText('Comment (C)')
        self._comment.setMinimumWidth(160)
        self._comment.textEdited.connect(self._on_comment_edited)
        self._comment.installEventFilter(self)
        bar.addWidget(self._comment, 1)
        bar.addSpacing(10)

        self._measure_box = QCheckBox("Add Ozen's values")
        self._measure_box.setToolTip("Record Ozen's values for the ticked overlays at each row's time; "
                                     "they are written as ozen_* columns")
        self._measure_box.setChecked(self._win.review_setting('measure', False))
        self._measure_box.toggled.connect(self._on_measure_toggled)
        bar.addWidget(self._measure_box)
        self._measure_all_btn = QPushButton('Measure all')
        self._measure_all_btn.setToolTip("Open every row shown, in this order, and record Ozen's values")
        self._measure_all_btn.clicked.connect(self._toggle_measure_all)
        bar.addWidget(self._measure_all_btn)
        self._measured_label = QLabel()
        bar.addWidget(self._measured_label)
        bar.addSpacing(10)

        cols_btn = QPushButton('Columns…')
        cols_btn.setToolTip('Choose which columns hold the audio file, time, start/end, label')
        cols_btn.clicked.connect(self._choose_columns)
        bar.addWidget(cols_btn)
        close_btn = QPushButton('Close review')
        close_btn.setToolTip('Save the review and close it')
        close_btn.clicked.connect(self.close_review)
        bar.addWidget(close_btn)
        outer.addLayout(bar)

        self._message = QLabel()
        self._message.setWordWrap(True)
        self._message.setStyleSheet('color: #8a5300;')
        self._message.hide()
        outer.addWidget(self._message)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(2)
        filt = QHBoxLayout()
        self._flag_filter = QComboBox()
        self._flag_filter.addItem('All rows', None)
        self._flag_filter.addItem('Unreviewed', '')
        for fl in rt.FLAGS:
            self._flag_filter.addItem(fl['label'], fl['value'])
        self._flag_filter.currentIndexChanged.connect(self._refilter)
        filt.addWidget(self._flag_filter)
        self._search = QLineEdit()
        self._search.setPlaceholderText('Search')
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._refilter)
        filt.addWidget(self._search, 1)
        self._shown_label = QLabel()
        self._shown_label.setStyleSheet('color: gray;')
        filt.addWidget(self._shown_label)
        self._save_label = QLabel()
        self._save_label.setStyleSheet('color: gray;')
        filt.addWidget(self._save_label)
        lv.addLayout(filt)

        self._model = _RowsModel(self)
        self._view = QTableView()
        self._view.setModel(self._model)
        self._view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._view.verticalHeader().hide()
        self._view.verticalHeader().setDefaultSectionSize(20)
        self._view.horizontalHeader().setSectionsClickable(True)
        self._view.horizontalHeader().sectionClicked.connect(self._sort_by)
        self._view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self._view.setWordWrap(False)
        # Clicking a row, or moving through the rows with the arrow keys, opens it
        self._view.selectionModel().currentRowChanged.connect(self._on_current_row_changed)
        self._view.clicked.connect(self._on_row_clicked)
        self._view.viewport().installEventFilter(self)
        self._selecting = False
        # Whether the last mouse press was on the row already open (seen
        # before Qt moves the current row, which opens a new one)
        self._press_on_open_row = False
        # The table should not swallow the review keys (PageDown etc.)
        self._view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        lv.addWidget(self._view, 1)
        splitter.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        rv.setSpacing(3)
        self._detail_head = QLabel()
        self._detail_head.setTextFormat(Qt.TextFormat.RichText)
        rv.addWidget(self._detail_head)
        self._detail_times = QLabel()
        self._detail_times.setStyleSheet('color: gray;')
        rv.addWidget(self._detail_times)
        trow = QHBoxLayout()
        self._moved_label = QLabel()
        trow.addWidget(self._moved_label)
        self._reset_time_btn = QPushButton('Reset')
        self._reset_time_btn.setToolTip("Measure at the row's own time again")
        self._reset_time_btn.clicked.connect(lambda: self._set_time(None))
        trow.addWidget(self._reset_time_btn)
        self._set_time_btn = QPushButton('Time = cursor (T)')
        self._set_time_btn.setToolTip('Measure this row at the cursor instead (T); written as review_time')
        self._set_time_btn.clicked.connect(self.set_time_here)
        trow.addWidget(self._set_time_btn)
        trow.addStretch(1)
        rv.addLayout(trow)
        brow = QHBoxLayout()
        self._bounds_label = QLabel()
        brow.addWidget(self._bounds_label)
        self._set_start_btn = QPushButton('Start = cursor (S)')
        self._set_start_btn.setToolTip("Move this row's interval's start boundary to the cursor (S); "
                                       'written as review_start')
        self._set_start_btn.clicked.connect(lambda: self.set_boundary_here('start'))
        brow.addWidget(self._set_start_btn)
        self._set_end_btn = QPushButton('End = cursor (E)')
        self._set_end_btn.setToolTip("Move this row's interval's end boundary to the cursor (E); "
                                     'written as review_end')
        self._set_end_btn.clicked.connect(lambda: self.set_boundary_here('end'))
        brow.addWidget(self._set_end_btn)
        brow.addStretch(1)
        self._bounds_row = QWidget()
        self._bounds_row.setLayout(brow)
        brow.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self._bounds_row)
        self._compare = QTableWidget(0, 4)
        self._compare.setHorizontalHeaderLabels(['', 'Table', 'Ozen', 'Δ'])
        self._compare.verticalHeader().hide()
        self._compare.verticalHeader().setDefaultSectionSize(20)
        self._compare.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._compare.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._compare.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        rv.addWidget(self._compare, 1)
        self._detail_note = QLabel()
        self._detail_note.setWordWrap(True)
        self._detail_note.setStyleSheet('color: gray;')
        rv.addWidget(self._detail_note)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([800, 320])
        outer.addWidget(splitter, 1)

    # ── Loading / closing ────────────────────────────────────────────────

    def load(self, path: str, pool: Optional[list[str]] = None) -> bool:
        """Start reviewing a table (resuming from its sidecar if the user wants).

        ``pool``: the files to find recordings among (a review folder's);
        default: the table's folder, a few levels down.
        """
        from ..review.session import output_path_for
        source = Path(path)
        out = output_path_for(path)
        if out != source and out.exists():
            box = QMessageBox(self._win)
            box.setWindowTitle('Review')
            box.setText(f'A review of this table was saved in {out.name}.')
            box.setInformativeText('Resume it, or start over (replacing it when you flag a row)?')
            resume = box.addButton('Resume', QMessageBox.ButtonRole.AcceptRole)
            fresh = box.addButton('Start over', QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(resume)
            box.exec()
            if box.clickedButton() is resume:
                path = str(out)
            elif box.clickedButton() is not fresh:
                return False
        try:
            text = Path(path).read_text(encoding='utf-8-sig')
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.critical(self._win, 'Review', f'Could not read the table:\n{e}')
            return False
        chosen: dict = {}
        while True:
            try:
                session = ReviewSession(path, text, registry_columns(), chosen, pool=pool)
                break
            except ReviewError as e:
                if 'time column' not in str(e):
                    QMessageBox.critical(self._win, 'Review', str(e))
                    return False
                headers = rt.parse_table(text, Path(path).name).headers
                dlg = ColumnsDialog(headers, chosen or detected_roles(headers), self._win,
                                    note="Ozen couldn't tell which column holds the time. "
                                         'Pick the time column, or the start and end columns.')
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return False
                chosen = dlg.chosen()
        # The review is written beside the table the user picked
        session.output_path = out
        # Resuming (or opening a review itself): edited TextGrids on disk are this review's
        session.resume_edits = Path(path) == out
        self.save()
        self._start(session)
        return True

    def _start(self, session: ReviewSession):
        self._stop_measuring()
        self.session = session
        self.index = -1
        self._ready_row = -1
        self._loaded_key = None
        self._capture_seq = {}
        self._dirty = False
        self._edited_key = None
        self._model.sort_col = None
        self._model.descending = False
        self._name_label.setText(f'Review: {session.name}')
        self._name_label.setToolTip(f'{session.path}\nSaved to {session.output_path}')
        self._folder_btn.setVisible(session.has_audio_column)
        self._win._spectrogram.set_reference_marks([])
        self._set_tag_filters(session)
        self._refilter()
        self._view.resizeColumnsToContents()
        for c in range(self._model.columnCount()):
            self._view.setColumnWidth(c, min(self._view.columnWidth(c), 220))
        self._save_label.setText(f'→ {session.output_path.name}')
        self._save_label.setToolTip(f'Flags and comments are saved as you go to\n{session.output_path}')
        self._update_bar()
        first = next((i for i, r in enumerate(session.rows) if r.valid), None)
        if not session.has_audio_column:
            self._set_message('No audio column: rows refer to the recording that is open.'
                              if self._win.review_duration() is not None
                              else 'No audio column: open the recording this table is about, then pick a row.')
            if first is not None and self._win.review_duration() is not None:
                self.open_row(self._model.order[0] if self._model.order else first)
        elif first is not None:
            self.open_row(first)

    def close_review(self):
        self.save()
        self._stop_measuring()
        self.session = None
        self.index = -1
        self._ready_row = -1
        self._win._spectrogram.set_reference_marks([])
        self._model.reset(None, [])
        self._win.review_closed()

    def shutdown(self):
        """The window is closing: save, stop timers."""
        self._stop_measuring()
        self.save()
        self._autosave_timer.stop()

    def save(self):
        if self.session is None:
            return
        self._flush_edits()
        if not self._dirty:
            return
        self._autosave_timer.stop()
        try:
            self.session.save(registry_order())
            self._dirty = False
            self._save_label.setText(f'Saved → {self.session.output_path.name}')
        except OSError as e:
            self._set_message(f'Could not save the review to {self.session.output_path}: {e}')

    def _changed(self):
        self._dirty = True
        self._save_label.setText(f'… {self.session.output_path.name}')
        self._autosave_timer.start()

    # ── Edited TextGrids (REVIEW_SPEC §10) ───────────────────────────────

    def _current_key(self):
        """The recording the editor shows, as a row file key, or None when it isn't the review's."""
        s = self.session
        if s is None:
            return None
        if not s.has_audio_column:
            return 'open' if self._win.review_duration() is not None else None
        key = self._loaded_key
        if key is None or not self._win.review_is_current(key[0]):
            return None
        return key

    def _sidecar_for(self, key) -> Optional[Path]:
        if key == 'open':
            audio, tg = self._win.review_current_files()
            return textgrid_sidecar(audio, tg)
        return textgrid_sidecar(*key)

    def annotations_edited(self):
        """The tiers changed (MainWindow): the review keeps them for this recording."""
        if self.session is None:
            return
        key = self._current_key()
        if key is None:
            return
        self._edited_key = key
        self._changed()

    def _flush_edits(self):
        """Write the open recording's edited tiers to its ``.review.TextGrid`` (a document: ``.review.mzd``)."""
        s = self.session
        key = self._edited_key
        if s is None or key is None or key != self._current_key():
            return
        annotations = self._win.review_annotations()
        # An open .mzd document stays a document (REVIEW_SPEC §12): <stem>.review.mzd
        doc = self._win.review_document()
        path = s.edits.get(key) or self._sidecar_for(key)
        if annotations is None or path is None:
            return
        if doc is not None and path.suffix.lower() != '.mzd':
            path = path.with_suffix('.mzd')
        elif doc is None and path.suffix.lower() == '.mzd':
            path = path.with_suffix('.TextGrid')
        tmp = path.with_name(path.name + '.tmp')
        try:
            if doc is not None:
                doc.save(tmp)
            else:
                write_textgrid(annotations, tmp)
            os.replace(tmp, path)
        except OSError as e:
            self._set_message(f'Could not save the edited annotations to {path}: {e}')
            return
        self._edited_key = None
        s.edits[key] = path
        self._win.review_edits_saved(path)
        self._update_save_label()

    def _update_save_label(self):
        s = self.session
        if s is None:
            return
        n = len(s.edits)
        if n:
            tip = '\n'.join(str(p) for p in s.edits.values())
            self._save_label.setToolTip(f'Flags and comments are saved as you go to\n{s.output_path}'
                                        f'\nEdited TextGrids ({n}):\n{tip}')

    def _on_boundaries_moved(self, moved: list, frm: float, to: float):
        """Boundaries moved in the editor: the rows of this recording sharing them follow."""
        s = self.session
        if s is None or not s.has_tier_column:
            return
        key = self._current_key()
        if key is None:
            return
        tiers = rb.tiers_of(self._win.review_annotations())
        changed = s.follow_move(list(moved), frm, to, tiers, key)
        if not changed:
            return
        for i in changed:
            self._model.refresh_row(i)
        if self.index in changed and self._ready_row == self.index:
            self._win.review_set_selection(*s.bounds[self.index])
        self._changed()
        self._update_detail()

    # ── Rows ─────────────────────────────────────────────────────────────

    def _set_tag_filters(self, session):
        """The flag filter: the flags, then one entry per tag in the table (REVIEW_SPEC §3)."""
        f = self._flag_filter
        f.blockSignals(True)
        try:
            keep = f.currentData()
            while f.count() > 2 + len(rt.FLAGS):
                f.removeItem(f.count() - 1)
            for tag, n in rt.tag_counts(session.rows):
                f.addItem(f'Tag: {tag} ({n})', f'tag:{tag}')
            k = f.findData(keep)
            f.setCurrentIndex(k if k >= 0 and keep is not None else 0)
        finally:
            f.blockSignals(False)

    def _refilter(self, *_):
        s = self.session
        if s is None:
            return
        order = visible_order(s, self._flag_filter.currentData(), self._search.text(),
                              self._model.sort_col, self._model.descending)
        self._model.current = self.index
        self._model.reset(s, order)
        self._shown_label.setText(f'{len(order)} shown')
        self._select_current()

    def _sort_by(self, section: int):
        s = self.session
        if s is None:
            return
        col = section - 2
        if not 0 <= col < len(s.table.headers):
            return
        m = self._model
        if m.sort_col != col:
            m.sort_col, m.descending = col, False
        elif not m.descending:
            m.descending = True
        else:
            m.sort_col = None
        self._refilter()

    def _select_current(self):
        self._selecting = True
        try:
            if self.index in self._model.order:
                r = self._model.order.index(self.index)
                self._view.selectRow(r)
                self._view.scrollTo(self._model.index(r, 0))
            else:
                self._view.clearSelection()
        finally:
            self._selecting = False

    def _on_current_row_changed(self, current, _previous):
        if self._selecting or not current.isValid() or current.row() >= len(self._model.order):
            return
        i = self._model.order[current.row()]
        if i != self.index:
            self.open_row(i)

    def _on_row_clicked(self, idx):
        # Re-clicking the open row shows it again (e.g. after panning away);
        # a click that changed rows already opened it via currentRowChanged.
        if self._press_on_open_row and idx.isValid() and idx.row() < len(self._model.order) \
                and self._model.order[idx.row()] == self.index:
            self.open_row(self.index)

    def step(self, delta: int):
        s = self.session
        order = self._model.order
        if s is None or not order:
            return
        if self.index in order:
            k = order.index(self.index) + delta
            if 0 <= k < len(order):
                self.open_row(order[k])
            return
        if self.index < 0:
            self.open_row(order[0] if delta > 0 else order[-1])
            return
        # The open row has left the filter (e.g. just flagged while showing
        # Unreviewed): go on from where it sits in the unfiltered order.
        shown = set(order)
        every = visible_order(s, None, '', self._model.sort_col, self._model.descending)
        k = every.index(self.index) + delta
        while 0 <= k < len(every):
            if every[k] in shown:
                self.open_row(every[k])
                return
            k += delta

    def open_row(self, i: int) -> bool:
        """Open row i: load its recording when it isn't the current one, then show the token."""
        s = self.session
        if s is None or not 0 <= i < len(s.rows):
            return False
        self._win.review_leave_row()
        prev = self.index
        self.index = i
        self._ready_row = -1
        self._model.current = i
        self._model.refresh_row(prev)
        self._model.refresh_row(i)
        self._select_current()
        self._update_bar()
        self._update_detail()       # the row's own text now; Ozen's values once ready
        row = s.rows[i]
        if not row.valid:
            self._win._spectrogram.set_reference_marks([])
            self._set_message(f'Row {i + 1} has no usable time (or its end is before its start).')
            return False
        files = s.files_for_row(i)
        if files.error:
            self._win._spectrogram.set_reference_marks([])
            self._set_message(f'Row {i + 1}: {files.error}.')
            return False
        if files.audio is not None:
            key = (files.audio, files.textgrid)
            if key != self._loaded_key or not self._win.review_is_current(files.audio):
                # Keep the edits of the recording being left; open this one's own
                self._flush_edits()
                edited = s.edited_textgrid_for(key, textgrid_sidecar(files.audio, files.textgrid))
                self._set_message(f'Loading {Path(files.audio).name}…')
                QApplication.processEvents()
                ok, err = self._win.review_load_recording(
                    files.audio, str(edited) if edited is not None else files.textgrid)
                if not ok:
                    self._loaded_key = None
                    self._win._spectrogram.set_reference_marks([])
                    self._set_message(f'Row {i + 1}: {err}' if err else f'Row {i + 1} was not opened.')
                    return False
                self._loaded_key = key
        duration = self._win.review_duration()
        if duration is None:
            self._set_message('Open the recording this table is about first.')
            return False
        view = rt.row_view(row.time, row.start, row.end, duration)
        cursor = row.review_time if row.review_time is not None else view.cursor
        moved = s.bounds[i]
        self._win.review_show(view.window, cursor, moved if moved is not None else view.selection)
        self._win._spectrogram.set_reference_marks(self._marks(i, view.cursor))
        self._set_message('')
        if row.tier and s.row_interval(i, rb.tiers_of(self._win.review_annotations())) is None:
            b = s.row_bounds(i)
            self._set_message(f'Row {i + 1}: no interval {b[0]:.3f}–{b[1]:.3f} s on tier "{row.tier}".'
                              if b is not None else f'Row {i + 1} has no start and end.')
        self._ready_row = i
        self._update_detail()
        self._capture()
        return True

    def _marks(self, i: int, t: float) -> list:
        s = self.session
        marks = []
        for col, reg in s.pairs.items():
            value = rt.parse_number(s.table.rows[i][col])
            o = overlay_for_column(reg)
            if value is None or o is None or o[0].scale not in ('hz', 'log_pitch'):
                continue
            marks.append((t, value, o[0].key, s.table.headers[col]))
        return marks

    # ── Flags, comment, time ─────────────────────────────────────────────

    def toggle_flag(self, flag: str):
        if self.session is None or self.index < 0:
            self._update_bar()
            return
        self.session.toggle_flag(self.index, flag)
        self._changed()
        self._model.refresh_row(self.index)
        self._update_bar()

    def focus_comment(self):
        if self.index >= 0:
            self._comment.setFocus()
            self._comment.selectAll()

    def _on_comment_edited(self, text: str):
        if self.session is None or self.index < 0:
            return
        self.session.set_comment(self.index, text)
        self._changed()
        self._model.refresh_row(self.index)

    def _leave_comment(self):
        self._win.review_return_focus()

    def eventFilter(self, obj, event):
        view = getattr(self, '_view', None)     # filters run while _build is still going
        if view is not None and obj is view.viewport() and event.type() == QEvent.Type.MouseButtonPress:
            idx = self._view.indexAt(event.position().toPoint())
            self._press_on_open_row = (idx.isValid() and idx.row() < len(self._model.order)
                                       and self._model.order[idx.row()] == self.index)
            return False
        # Enter / Escape leave the comment.  Consumed here: QLineEdit lets
        # Return propagate, and MainWindow would add a boundary for it.
        if obj is self._comment and event.type() == QEvent.Type.KeyPress \
                and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._leave_comment()
            return True
        return super().eventFilter(obj, event)

    def set_time_here(self):
        if self.index >= 0:
            self._set_time(round(self._win.review_cursor(), 4))

    def _set_time(self, t: Optional[float]):
        s = self.session
        i = self.index
        if s is None or i < 0:
            return
        s.set_review_time(i, t)
        self._changed()
        self._model.refresh_row(i)
        if self._ready_row == i:
            row = s.rows[i]
            own = row.time if row.time is not None else row.start
            self._win.review_set_cursor(t if t is not None else own)
        self._update_detail()
        self._capture()

    def set_boundary_here(self, which: str) -> bool:
        """Move the open row's interval's start or end boundary to the cursor (S / E).

        Linked boundaries move too when linking is on; one undo step.  False,
        with a message, when it can't.
        """
        s = self.session
        i = self.index
        if s is None or i < 0 or self._ready_row != i:
            return False
        row = s.rows[i]
        if not row.tier:
            self._set_message("Setting a boundary needs a tier column naming the row's tier.")
            return False
        tiers = rb.tiers_of(self._win.review_annotations())
        iv = s.row_interval(i, tiers)
        if iv is None:
            self._set_message(f'Row {i + 1}: its interval is not on tier "{row.tier}".')
            return False
        n = len(tiers[iv.tier].intervals)
        k = iv.index if which == 'start' else iv.index + 1
        if not 1 <= k < n:
            self._set_message(f"The {which} of this interval is the edge of the tier; it can't move.")
            return False
        t = self._win.review_cursor()
        if not self._win.review_move_boundary(iv.tier, k, t):
            self._set_message(f"The {which} can't move to {t:.3f} s: it would reach a neighbouring boundary.")
            return False
        self._set_message('')
        return True

    # ── Keys ─────────────────────────────────────────────────────────────

    def handle_key(self, event: QKeyEvent, label_selected: bool = False) -> bool:
        """A review key (from MainWindow's event filter); True when handled.

        ``label_selected``: an annotation interval is selected, so printable
        keys belong to its label; only PageDown / PageUp are taken.
        """
        if label_selected and event.text() and event.text().isprintable():
            return False
        if self.session is None or not self.isVisible():
            return False
        mods = event.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                    | Qt.KeyboardModifier.MetaModifier
                                    | Qt.KeyboardModifier.AltModifier)
        if mods:
            return False
        if event.isAutoRepeat() and event.key() not in (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
            return False
        if _is_text_input(QApplication.focusWidget()) or QApplication.activeModalWidget() is not None:
            return False
        name = _key_name(event)
        if not name:
            return False
        keys = rt.KEYS
        if name in keys['next']:
            self.step(1)
        elif name in keys['prev']:
            self.step(-1)
        elif name in keys['comment'] and self.index >= 0:
            self.focus_comment()
        elif name in keys['set_time'] and self.index >= 0:
            self.set_time_here()
        elif name in keys['set_start'] and self.index >= 0:
            self.set_boundary_here('start')
        elif name in keys['set_end'] and self.index >= 0:
            self.set_boundary_here('end')
        else:
            flag = next((f['value'] for f in rt.FLAGS if f['key'] == name), None)
            if flag is None or self.index < 0:
                return False
            self.toggle_flag(flag)
        return True

    # ── Display ──────────────────────────────────────────────────────────

    def _set_message(self, text: str):
        self._message.setText(text)
        self._message.setVisible(bool(text))

    def _update_bar(self):
        s = self.session
        if s is None:
            return
        row = s.rows[self.index] if self.index >= 0 else None
        where = f'row {self.index + 1}' if self.index >= 0 else 'no row'
        self._count_label.setText(f'{where} of {len(s.rows)} · {s.flagged} flagged')
        for value, b in self._flag_buttons.items():
            b.setEnabled(row is not None)
            b.setChecked(row is not None and row.flag == value)
        self._comment.setEnabled(row is not None)
        if row is not None and self._comment.text() != row.comment:
            self._comment.setText(row.comment)
        elif row is None:
            self._comment.clear()
        self._folder_btn.setText(f'Add folder… ({len(s.pool)} files)' if s.pool else 'Add folder…')
        on = self._measure_box.isChecked()
        self._measure_all_btn.setVisible(on or self._measuring is not None)
        if self._measuring is not None:
            m = self._measuring
            self._measure_all_btn.setText('Stop')
            self._measured_label.setText(f"Measuring {m['n']}/{len(m['rows'])}")
        else:
            self._measure_all_btn.setText('Measure all')
            self._measured_label.setText(f'{s.measured} measured' if on or s.measured else '')

    def _update_detail(self):
        s = self.session
        i = self.index
        if s is None or i < 0:
            self._detail_head.setText('Pick a row, or press PageDown.')
            self._detail_times.clear()
            self._moved_label.clear()
            self._reset_time_btn.hide()
            self._set_time_btn.setEnabled(False)
            self._bounds_row.setVisible(False)
            self._compare.setRowCount(0)
            self._detail_note.clear()
            return
        row = s.rows[i]
        head = []
        label = label_of(s, i)
        if label:
            head.append(f'<b style="font-size: 13pt">{_esc(label)}</b>')
        if 'audio' in s.roles.roles:
            cell = s.table.rows[i][s.roles.roles['audio']]
            head.append(f'<span style="color: gray">{_esc(short_name(cell))}</span>')
        for t in row.tags:
            head.append(f'<span style="background: {TAG_COLOR.name()}; color: black">&nbsp;{_esc(t)}&nbsp;</span>')
        self._detail_head.setText('&nbsp;&nbsp;'.join(head) or f'Row {i + 1}')
        times = []
        if row.start is not None and row.end is not None:
            times.append(f'{row.start:.3f}–{row.end:.3f} s')
        if row.time is not None:
            times.append(f't = {row.time:.3f} s')
        self._detail_times.setText(' · '.join(times))
        moved = row.review_time is not None
        self._moved_label.setText(f'Moved to <b>{row.review_time:.3f} s</b>' if moved else '')
        self._reset_time_btn.setVisible(moved)
        self._set_time_btn.setEnabled(row.valid)
        self._bounds_row.setVisible(s.has_tier_column)
        if s.has_tier_column:
            b = s.bounds[i]
            if not row.tier:
                text = 'No tier for this row'
            elif b is not None and (b[0], b[1]) != (row.start, row.end):
                text = f'Reviewed <b>{b[0]:.3f}–{b[1]:.3f} s</b>'
            else:
                text = f'Tier "{_esc(row.tier)}"'
            self._bounds_label.setText(text + f' · {s.moved} row{"" if s.moved == 1 else "s"} moved')
            self._bounds_label.setToolTip("Drag the row's boundaries, or put the cursor where one belongs "
                                          'and press S (start) / E (end). Rows sharing a moved boundary follow.')
            self._set_start_btn.setEnabled(row.valid and bool(row.tier))
            self._set_end_btn.setEnabled(row.valid and bool(row.tier))

        t = s.measurement_time(row)
        features = self._win._spectrogram.get_features()
        idx = _nearest_frame(features, t) if (t is not None and self._ready_row == i) else None
        self._compare.setRowCount(len(s.pairs))
        for r, (col, reg) in enumerate(sorted(s.pairs.items())):
            theirs = rt.parse_number(s.table.rows[i][col])
            ours = None
            o = overlay_for_column(reg)
            if idx is not None and o is not None:
                arr = o[0].arrays(features)[o[1]]
                if arr is not None and idx < len(arr) and np.isfinite(arr[idx]):
                    ours = float(arr[idx])
            dec = _decimals(reg)
            diff = theirs - ours if theirs is not None and ours is not None else None
            cells = [s.table.headers[col], _fmt(theirs, dec), _fmt(ours, dec), _fmt(diff, dec)]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 0 and reg != s.table.headers[col]:
                    item.setToolTip(f"paired with Ozen's {reg}")
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 3 and diff is not None and abs(diff) > abs(ours) * 0.2:
                    item.setForeground(QBrush(QColor(200, 0, 0)))
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self._compare.setItem(r, c, item)
        if not s.pairs:
            note = 'No value columns match an Ozen measure (F1, F2, Pitch/F0, HNR, ...).'
        elif t is None:
            note = 'This row has no usable time (or its end is before its start).'
        else:
            note = f'Ozen at t = {t:.3f} s; ◇ marks the table\'s values on the spectrogram.'
            if self._measure_box.isChecked():
                rec = s.measures[i]
                note += (f' Recorded {len(rec) - 1} values.' if rec
                         else ' Waiting for the analysis to record values…')
        self._detail_note.setText(note)

    def _on_display_changed(self):
        if self.session is None:
            return
        self._update_detail()
        self._capture()

    # ── Ozen's values ────────────────────────────────────────────────────

    def _on_measure_toggled(self, on: bool):
        self._win.review_set_setting('measure', on)
        self._update_bar()
        self._update_detail()
        self._capture()

    def _capture(self):
        """Record Ozen's values for the open row, if enabled and the analysis covers its time."""
        s = self.session
        i = self._ready_row
        if s is None or i < 0 or i != self.index or not self._measure_box.isChecked():
            return
        t = s.measurement_time(s.rows[i])
        features = self._win._spectrogram.get_features()
        idx = _nearest_frame(features, t) if t is not None else None
        if idx is None:
            return
        values = overlay_registry.values_at(features, idx)
        record = {'time': rt.format_time(t)}
        for c in overlay_registry.columns_for(self._win._spectrogram.visible_overlays(), features):
            v = values.get(c)
            record[c] = '' if v is None else f'{v:.{_decimals(c)}f}'
        self._capture_seq[i] = self._capture_seq.get(i, 0) + 1
        if s.measures[i] == record:
            return
        s.measures[i] = record
        self._changed()
        self._model.refresh_row(i)
        self._update_bar()
        self._update_detail()

    def _toggle_measure_all(self):
        if self._measuring is not None:
            self._stop_measuring('Measuring stopped.')
            return
        s = self.session
        if s is None:
            return
        rows = [i for i in self._model.order if s.rows[i].valid]
        if not rows:
            return
        self._measure_box.setChecked(True)
        self._measuring = {'rows': rows, 'n': 0, 'missed': 0, 'phase': 'open'}
        self._update_bar()
        self._measure_timer.start()

    def _stop_measuring(self, message: str = ''):
        if self._measuring is None:
            return
        self._measuring = None
        self._measure_timer.stop()
        self._update_bar()
        if message:
            self._set_message(message)
        self.save()

    def _measure_tick(self):
        """Measure all, one step: open the next row, then wait for its record and an idle analysis."""
        m = self._measuring
        s = self.session
        if m is None or s is None:
            self._measure_timer.stop()
            return
        if m['phase'] == 'open':
            if m['n'] >= len(m['rows']):
                total, missed = len(m['rows']), m['missed']
                self._stop_measuring(
                    f'Measured {total - missed} of {total} rows; {missed} could not be opened or analysed.'
                    if missed else f'Measured all {total} rows.')
                return
            i = m['rows'][m['n']]
            m['row'] = i
            m['before'] = self._capture_seq.get(i, 0)
            m['deadline'] = _time.monotonic() + MEASURE_ROW_TIMEOUT_S
            m['idle'] = 0
            m['phase'] = 'wait'
            self._measure_timer.stop()      # a load may show a dialog
            opened = self.open_row(i)
            if self._measuring is not m:
                return
            self._measure_timer.start()
            if not opened:
                m['missed'] += 1
                self._measure_next(m)
            return
        i = m['row']
        captured = self._capture_seq.get(i, 0) > m['before']
        idle = captured and not self._win.review_analysis_busy()
        m['idle'] = m['idle'] + 1 if idle else 0
        if m['idle'] >= 3:
            # Settled: the analysis may have replaced the first record since
            self._capture()
            self._measure_next(m)
        elif _time.monotonic() > m['deadline']:
            if not captured:
                m['missed'] += 1
            self._measure_next(m)

    def _measure_next(self, m: dict):
        m['n'] += 1
        m['phase'] = 'open'
        self._update_bar()

    # ── Files ────────────────────────────────────────────────────────────

    def _add_folder(self):
        s = self.session
        if s is None:
            return
        folder = QFileDialog.getExistingDirectory(self._win, 'Folder with the audio and TextGrid files',
                                                  s.base)
        if not folder:
            return
        n = s.add_folder(folder)
        self._set_message(f'Added {n} file{"" if n == 1 else "s"}.')
        self._update_bar()
        if self.index < 0:
            first = next((i for i in self._model.order if s.rows[i].valid), None)
            if first is not None:
                self.open_row(first)
        else:
            self._loaded_key = None
            self.open_row(self.index)

    def _choose_columns(self):
        s = self.session
        if s is None:
            return
        dlg = ColumnsDialog(s.table.headers, s.roles.roles, self._win)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        # The rows are re-read with the new roles; the review so far comes
        # back from the output, when it is this review's (written by this
        # session, or the file being resumed) -- never a sidecar the user
        # chose to start over from.
        self.save()
        own = s.saved or Path(s.path).resolve() == s.output_path.resolve()
        try:
            text = s.output_path.read_text(encoding='utf-8') if own and s.output_path.exists() \
                else Path(s.path).read_text(encoding='utf-8-sig')
            new = ReviewSession(s.path, text, registry_columns(), dlg.chosen(), pool=s.pool)
        except (OSError, ReviewError) as e:
            QMessageBox.critical(self._win, 'Review', str(e))
            return
        new.output_path = s.output_path
        new.saved = s.saved
        new.edits = s.edits
        new.resume_edits = s.resume_edits
        self._start(new)


def _fmt(v: Optional[float], decimals: int) -> str:
    return '–' if v is None else f'{v:.{decimals}f}'


def _esc(text: str) -> str:
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
