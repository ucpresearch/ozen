"""
Main application window for Ozen.

This module contains the MainWindow class, which is the central hub of
the application. It coordinates all the major components:

Components:
    - WaveformWidget: Displays the audio waveform
    - SpectrogramWidget: Displays spectrogram with acoustic overlays
    - AnnotationEditorWidget: Displays and edits annotation tiers
    - AudioPlayer: Handles audio playback
    - Control panel: Settings for spectrogram, formants, overlays

Responsibilities:
    - Layout management (splitter between views)
    - Menu and toolbar creation
    - Keyboard shortcut handling
    - Synchronization between views (time range, cursor, selection)
    - File I/O (audio, TextGrid, TSV)
    - Feature extraction (background thread)
    - Save/autosave state management
    - Playback control

Signal Connections:
    The main window connects signals between the three display widgets
    to keep them synchronized. When one widget changes its view range,
    cursor position, or selection, the change is propagated to the others.

Threading:
    Feature extraction runs via a persistent background worker with a
    tile cache (FeatureCache + FeatureWorker in analysis.feature_cache)
    to keep the UI responsive. Progress is reported via Qt signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import copy
import glob
import traceback
import tempfile
import os
import re
import uuid

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QMetaObject, Q_ARG, Qt as QtCore, QEvent
from PyQt6.QtGui import QAction, QKeySequence, QKeyEvent, QShortcut, QIcon
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFileDialog, QProgressDialog, QStatusBar, QToolBar,
    QCheckBox, QComboBox, QLabel, QSplitter, QGroupBox,
    QMessageBox, QPushButton, QInputDialog,
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGridLayout, QSpinBox,
    QStackedWidget, QDockWidget, QApplication
)

from ..audio.loader import load_audio, AudioData
from ..audio.player import AudioPlayer
import numpy as np

from ..analysis.acoustic import extract_features, compute_spectrogram, AcousticFeatures, estimate_speaker_params, get_current_backend
from ..analysis.feature_cache import FeatureCache, FeatureWorker, make_params_key
from ..analysis.subprocess_pool import get_pool as get_subprocess_pool, shutdown_pool as shutdown_subprocess_pool
from ..analysis import (
    get_available_backends_display, get_current_backend_display, switch_backend,
)
from ..visualization.waveform import WaveformWidget
from ..visualization.spectrogram import SpectrogramWidget
from .mirror import MirrorWindow
from .overlay_bar import OverlayBar
from ..visualization import overlays as overlay_registry
from ..annotation import (
    AnnotationSet, AnnotationEditorWidget,
    read_textgrid, write_textgrid, read_tsv, write_tsv
)
from ..config import config, reload_config
from ..plugins import FormantMethod, formant_methods, get_method, load_plugins, measure_job
from .plugin_host import PluginHost, PoolJob
from ..mzd.document import DocEditor, is_mzd, mzd_path, read_document


# Naming scheme for the per-session working wav.  The PID lets a
# subsequent ozen launch identify orphans (process not alive → safe
# to delete) without trampling another live ozen instance's file.
_WORKING_WAV_DIR = Path(tempfile.gettempdir())
_WORKING_WAV_PREFIX = "ozen-edit-"


def _cleanup_orphan_working_files() -> None:
    """Remove ``ozen-edit-<pid>-*.wav`` files whose owning PID is dead.

    Called once at startup.  If a previous ozen crashed, its working
    wav is left behind; we reclaim it.  We never touch a file whose
    PID is still alive — another ozen might be running concurrently.
    """
    pattern = str(_WORKING_WAV_DIR / f"{_WORKING_WAV_PREFIX}*.wav")
    for path_str in glob.glob(pattern):
        path = Path(path_str)
        # Filename: ozen-edit-<pid>-<hex>.wav
        stem = path.stem  # ozen-edit-<pid>-<hex>
        try:
            pid_part = stem.split('-')[2]
            pid = int(pid_part)
        except (IndexError, ValueError):
            continue
        try:
            os.kill(pid, 0)
            # Live PID — leave the file alone.
        except ProcessLookupError:
            try:
                path.unlink()
            except OSError:
                pass
        except PermissionError:
            # Different user owns the PID; leave it.
            pass


@dataclass
class AudioClipboard:
    """Single-slot clipboard for Ctrl+X → Ctrl+V audio editing.

    Holds the cut audio (samples, sample_rate, channels) plus a
    snapshot of the annotation boundaries and data points within
    the cut, all expressed in clipboard-relative time so the paste
    site can offset them to the insertion point.
    """
    samples: 'np.ndarray'  # float32, shape (N,) for mono or (N, channels)
    sample_rate: int
    channels: int
    duration: float
    # tier_name → list of (rel_time, label_after_boundary)
    boundaries_per_tier: dict
    # list of (rel_time, frequency)
    data_points: list


@dataclass
class _CutEntry:
    """Undo payload for a single Ctrl+X."""
    samples_removed: 'np.ndarray'  # float32 copy
    start_time: float
    end_time: float
    # tier_name → list of (abs_time_before_cut, label_after_boundary)
    boundaries_per_tier: dict
    # full DataPoint objects with their original times/freqs
    data_points_dropped: list


@dataclass
class _PasteEntry:
    """Undo payload for a single Ctrl+V (and what redo pastes again)."""
    insert_time: float
    insert_duration: float
    # The pasted clip: samples, tier_name → [(rel_time, label)] (labels
    # dropped, as pasted), data points [(rel_time, frequency)]
    samples: 'np.ndarray | None' = None
    boundaries_per_tier: dict | None = None
    data_points: list | None = None
    # Each tier as it was before the paste (Tier.snapshot), so undo gives
    # it back exactly (a boundary at the paste time included)
    tiers_before: dict | None = None


def _spectrogram_job(
    file_path: str,
    window_length: float,
    max_frequency: float,
    start_time: float,
    end_time: float,
):
    """Picklable subprocess entry point for spectrogram computation.

    Module-level and import-local so ProcessPoolExecutor can dispatch
    it cleanly under the ``spawn`` context.
    """
    from ozen.analysis.acoustic import compute_spectrogram as _cs
    return _cs(
        file_path,
        window_length=window_length,
        max_frequency=max_frequency,
        dynamic_range=70.0,
        start_time=start_time,
        end_time=end_time,
    )


class SpectrogramComputeThread(QThread):
    """
    Dispatcher thread that runs spectrogram computation in a subprocess.

    ``scipy.signal.spectrogram`` is partly GIL-releasing (native C) but
    the surrounding numpy work holds the GIL long enough to stall the
    parent's Qt event loop during panning.  Running it in the shared
    process pool keeps the main process's GIL completely free — the
    QThread just submits to the pool, waits on the :class:`Future`, and
    emits the result back on the main thread.

    Signals:
        finished(tuple): (times, freqs, spec_db, start_time, end_time)
        error(str): Error message if computation fails
    """

    finished = pyqtSignal(object)  # tuple of (times, freqs, spec_db, start, end)
    error = pyqtSignal(str)

    def __init__(self, file_path: str, window_length: float, max_frequency: float,
                 start_time: float, end_time: float):
        super().__init__()
        self.file_path = file_path
        self.window_length = window_length
        self.max_frequency = max_frequency
        self.start_time = start_time
        self.end_time = end_time

    def run(self):
        try:
            pool = get_subprocess_pool()
            future = pool.submit(
                _spectrogram_job,
                self.file_path, self.window_length, self.max_frequency,
                self.start_time, self.end_time,
            )
            times, freqs, spec_db = future.result()
            self.finished.emit((times, freqs, spec_db, self.start_time, self.end_time))
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class _VowelOverlayThread(QThread):
    """Dispatcher thread that runs the vowel-only overlay in a subprocess.

    The rows come from the formant method's ``measure``, which may hold
    the GIL and stall Qt repaints.  Same fix as for feature tiles /
    spectrogram: submit to the shared ``ProcessPoolExecutor`` and
    ``future.result()`` on this QThread, keeping the main process's GIL
    free.

    The QThread itself only does the fast step — writing the sparse
    rows back into the AcousticFeatures arrays — once rows are back
    from the subprocess.
    """

    # ``finished`` emits (features, rows) so MainWindow can both render
    # the overlay and stash the raw rows for Ctrl+C in vowel-mode.
    finished = pyqtSignal(object, object)  # AcousticFeatures, list[dict]
    error = pyqtSignal(str)

    def __init__(
        self,
        features: AcousticFeatures,
        file_path: str,
        method_id: str,
        vowel_display: dict,
        vowel_intervals: list,
        view_start: float,
        view_end: float,
        settings: dict,
    ):
        super().__init__()
        self._features = features
        self._file_path = file_path
        self._method_id = method_id
        self._vd = vowel_display
        self._intervals = vowel_intervals
        self._view_start = view_start
        self._view_end = view_end
        self._settings = settings

    def run(self):
        try:
            in_view = [
                (s, e, lab) for s, e, lab in (self._intervals or [])
                if e >= self._view_start and s <= self._view_end
            ]
            # Always blank formants first so a pan into a region with
            # no vowels shows no overlay (not the previous view's one).
            for key in ('F1', 'F2', 'F3', 'F4'):
                self._features.formants[key][:] = np.nan
            for key in ('B1', 'B2', 'B3', 'B4'):
                self._features.bandwidths[key][:] = np.nan

            if not in_view or len(self._features.times) == 0:
                self.finished.emit(self._features, [])
                return

            pool = get_subprocess_pool()
            future = pool.submit(
                measure_job, self._method_id,
                self._file_path, in_view, self._vd, self._settings,
            )
            rows = future.result() or []

            _write_vowel_rows_to_features(self._features, rows)
            self.finished.emit(self._features, rows)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


def _write_vowel_rows_to_features(
    features: AcousticFeatures, rows: list[dict],
) -> None:
    """Write the sparse vowel-extraction rows into ``features`` in place.

    Cheap numpy-index work — no subprocess needed.  Assumes formant
    arrays have already been blanked by the caller.
    """
    times = features.times
    if len(times) == 0 or not rows:
        return
    for r in rows:
        t = r.get('time')
        if t in (None, ''):
            continue
        try:
            t_f = float(t)
        except (TypeError, ValueError):
            continue
        idx = int(np.clip(np.searchsorted(times, t_f), 0, len(times) - 1))
        if idx > 0 and abs(times[idx - 1] - t_f) < abs(times[idx] - t_f):
            idx -= 1
        for fkey, bkey in (('F1', 'B1'), ('F2', 'B2'), ('F3', 'B3')):
            fv = r.get(fkey)
            bv = r.get(bkey)
            if fv not in ('', None):
                features.formants[fkey][idx] = float(fv)
            if bv not in ('', None):
                features.bandwidths[bkey][idx] = float(bv)


class ExportFigureDialog(QDialog):
    """Dialog for exporting the current view as a publication-quality figure."""

    # Overlay display names and internal keys
    OVERLAY_NAMES = [
        ('pitch', 'Pitch (F0)'),
        ('formants', 'Formants (F1–F4)'),
        ('intensity', 'Intensity'),
        ('cog', 'Center of Gravity'),
        ('hnr', 'HNR'),
        ('spectral_tilt', 'Spectral Tilt'),
        ('a1p0', 'A1–P0 Nasal Ratio'),
        ('nasal_murmur', 'Nasal Murmur Ratio'),
    ]

    def __init__(self, parent=None, current_overlays: dict[str, bool] | None = None,
                 view_start: float = 0.0, view_end: float = 1.0,
                 duration: float = 1.0, default_path: str = ''):
        super().__init__(parent)
        self.setWindowTitle("Export Figure")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        # -- File path --
        file_layout = QHBoxLayout()
        self._path_label = QLabel(default_path or "(no file selected)")
        self._path_label.setStyleSheet("color: #444;")
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._browse)
        file_layout.addWidget(self._path_label, 1)
        file_layout.addWidget(self._browse_btn)
        layout.addWidget(QLabel("Output file:"))
        layout.addLayout(file_layout)
        self._file_path = default_path

        # -- Time range --
        time_group = QGroupBox("Time Range")
        time_layout = QFormLayout(time_group)

        self._use_view_range = QCheckBox("Use current view range")
        self._use_view_range.setChecked(True)
        self._use_view_range.toggled.connect(self._on_view_range_toggled)
        time_layout.addRow(self._use_view_range)

        self._start_spin = QDoubleSpinBox()
        self._start_spin.setRange(0, duration)
        self._start_spin.setDecimals(3)
        self._start_spin.setSuffix(" s")
        self._start_spin.setValue(view_start)
        self._start_spin.setEnabled(False)
        time_layout.addRow("Start:", self._start_spin)

        self._end_spin = QDoubleSpinBox()
        self._end_spin.setRange(0, duration)
        self._end_spin.setDecimals(3)
        self._end_spin.setSuffix(" s")
        self._end_spin.setValue(view_end)
        self._end_spin.setEnabled(False)
        time_layout.addRow("End:", self._end_spin)

        layout.addWidget(time_group)

        # -- Overlays --
        overlay_group = QGroupBox("Overlays")
        overlay_layout = QGridLayout(overlay_group)
        self._overlay_checks: dict[str, QCheckBox] = {}

        current = current_overlays or {}
        for i, (key, label) in enumerate(self.OVERLAY_NAMES):
            cb = QCheckBox(label)
            cb.setChecked(current.get(key, False))
            self._overlay_checks[key] = cb
            overlay_layout.addWidget(cb, i // 2, i % 2)

        layout.addWidget(overlay_group)

        # -- Options --
        options_group = QGroupBox("Options")
        options_layout = QFormLayout(options_group)

        self._legend_check = QCheckBox("Show legend")
        self._legend_check.setChecked(True)
        options_layout.addRow(self._legend_check)

        self._dpi_spin = QSpinBox()
        self._dpi_spin.setRange(72, 1200)
        self._dpi_spin.setValue(300)
        options_layout.addRow("DPI:", self._dpi_spin)

        self._width_spin = QDoubleSpinBox()
        self._width_spin.setRange(2.0, 30.0)
        self._width_spin.setDecimals(1)
        self._width_spin.setSuffix(" in")
        self._width_spin.setValue(10.0)
        options_layout.addRow("Width:", self._width_spin)

        height_row = QHBoxLayout()
        self._height_auto = QCheckBox("Auto")
        self._height_auto.setChecked(True)
        self._height_auto.toggled.connect(lambda on: self._height_spin.setEnabled(not on))
        self._height_spin = QDoubleSpinBox()
        self._height_spin.setRange(1.0, 30.0)
        self._height_spin.setDecimals(1)
        self._height_spin.setSuffix(" in")
        self._height_spin.setValue(4.0)
        self._height_spin.setEnabled(False)
        height_row.addWidget(self._height_spin)
        height_row.addWidget(self._height_auto)
        options_layout.addRow("Height:", height_row)

        layout.addWidget(options_group)

        # -- Buttons --
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", self._file_path,
            "PNG Images (*.png);;PDF Documents (*.pdf);;SVG Images (*.svg);;EPS Files (*.eps);;All Files (*)"
        )
        if path:
            self._file_path = path
            self._path_label.setText(path)

    def _on_view_range_toggled(self, checked: bool):
        self._start_spin.setEnabled(not checked)
        self._end_spin.setEnabled(not checked)

    def _on_accept(self):
        if not self._file_path:
            QMessageBox.warning(self, "Export Figure", "Please select an output file.")
            return
        self.accept()

    def get_settings(self) -> dict:
        """Return the export settings."""
        overlays = [key for key, cb in self._overlay_checks.items() if cb.isChecked()]
        return {
            'output_path': self._file_path,
            'start': self._start_spin.value() if not self._use_view_range.isChecked() else None,
            'end': self._end_spin.value() if not self._use_view_range.isChecked() else None,
            'overlays': overlays,
            'legend': self._legend_check.isChecked(),
            'dpi': self._dpi_spin.value(),
            'width': self._width_spin.value(),
            'height': None if self._height_auto.isChecked() else self._height_spin.value(),
        }


def _speaker_prepass_job(audio_path: str, method_options: dict) -> dict:
    """Picklable subprocess entry point for the speaker pre-pass."""
    from ozen.analysis.acoustic import estimate_speaker_params as _esp
    return _esp(audio_path, method_options=method_options)


class _EstimateSpeakerThread(QThread):
    """Background speaker pre-pass (pitch range + what plugin methods prepare).

    Runs :func:`estimate_speaker_params` in the shared subprocess pool so
    neither can stall the Qt event loop on the GIL.
    """

    # {pitch_floor, pitch_ceiling, prepared: {method id: dict}}
    result_ready = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, audio_path, method_options: dict):
        super().__init__()
        self.audio_path = audio_path
        self._method_options = method_options

    def run(self):
        try:
            future = get_subprocess_pool().submit(
                _speaker_prepass_job, str(self.audio_path), self._method_options)
            self.result_ready.emit(future.result() or {})
        except Exception as e:
            self.error.emit(str(e))


def _is_text_input(w) -> bool:
    """A widget that takes typed text (keys are its own)."""
    from PyQt6.QtWidgets import QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox
    if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
        return True
    return isinstance(w, QComboBox) and w.isEditable()


def _redo_key_sequences() -> list:
    """Redo's keys: the platform's (Ctrl+Shift+Z / Cmd+Shift+Z ...) plus Ctrl+Y."""
    keys = [QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")]
    for k in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo):
        if k not in keys:
            keys.append(k)
    return keys


def _is_redo_key(event) -> bool:
    """Ctrl+Shift+Z or Ctrl+Y (Cmd on macOS), or the platform's Redo key."""
    if event.matches(QKeySequence.StandardKey.Redo):
        return True
    mods = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
    ctrl = (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.MetaModifier)
    shift = Qt.KeyboardModifier.ShiftModifier
    key = event.key()
    return ((key == Qt.Key.Key_Z and any(mods == (c | shift) for c in ctrl))
            or (key == Qt.Key.Key_Y and mods in ctrl))


class MainWindow(QMainWindow):
    """
    Main application window for Ozen.

    This is the central class that creates and coordinates all UI components.
    It manages the application state including:
    - Currently loaded audio file
    - Extracted acoustic features
    - Annotation data and save state
    - Playback state

    The window layout consists of a vertical splitter with three panels:
    1. Waveform display (top)
    2. Spectrogram with overlays (middle)
    3. Annotation editor (bottom)

    Below the panels is a control panel with settings and a status bar.

    Key methods:
        _load_audio_file(): Load audio and compute spectrogram
        _start_feature_extraction(): Begin background feature extraction
        _save_textgrid() / _save_textgrid_as(): Save annotations
        _toggle_playback(): Play/pause audio
        setup_textgrid_from_path(): Load or create TextGrid from path

    State tracking:
        _is_dirty: True if annotations have unsaved changes
        _textgrid_path: Current save path for annotations
        _autosave_timer: Timer for periodic autosave
    """

    # Signal for thread-safe playback finished notification
    # (audio callback runs on separate thread, needs signal to update UI)
    _playback_finished_signal = pyqtSignal()

    def __init__(self):
        super().__init__()

        # Reclaim working wavs left behind by previous crashed
        # sessions.  Cheap; safe — only deletes files whose PID is
        # no longer alive.
        _cleanup_orphan_working_files()

        self._formant_methods: list[FormantMethod] = formant_methods()

        self._audio_data: AudioData | None = None
        self._features: AcousticFeatures | None = None
        self._player = AudioPlayer()
        self._current_file_path: str | None = None
        # Working temp wav.  Populated lazily on the first audio edit
        # (cut / paste).  Subprocess workers (spectrogram compute,
        # feature tile extraction, vowel overlay, speaker pre-pass)
        # all read via :py:attr:`_extraction_path` so they see the
        # edited buffer without anyone needing to re-pickle samples
        # across the process boundary.  See
        # ``_ensure_working_path`` / ``_rewrite_working_file``.
        self._working_audio_path: Path | None = None
        # Audio dirty flag, separate from ``_is_dirty`` (TextGrid).
        # Set on every cut/paste; cleared on save-audio.
        self._is_audio_dirty: bool = False
        # Single-slot audio clipboard for Ctrl+X → Ctrl+V.
        self._audio_clipboard: AudioClipboard | None = None
        # Audio undo entries paralleling ``_global_undo_stack`` —
        # whenever the global stack is tagged 'audio_cut' or
        # 'audio_paste', this stack holds the corresponding payload.
        self._audio_undo_stack: list = []
        # The undone ones (same payloads), for redo
        self._audio_redo_stack: list = []
        self._annotations: AnnotationSet | None = None

        # Tile-based feature cache + persistent worker.  All feature
        # extraction goes through the cache: a view maps to a set of
        # tiles (fixed tile_seconds wide), missing tiles are enqueued
        # on the worker, visible tiles at priority 0, adjacent
        # prefetches at priority 1.  Cache key is the full extraction
        # fingerprint, so any parameter change invalidates stale work.
        self._feature_cache = FeatureCache(
            tile_seconds=float(
                config['analysis'].get('feature_tile_seconds', 10.0)
            )
        )
        self._feature_worker = FeatureWorker()
        self._feature_worker.tile_ready.connect(self._on_tile_ready)
        self._feature_worker.tile_error.connect(self._on_tile_error)
        self._feature_worker.start()
        # The most-recently-requested params; used to ignore late
        # tiles that belong to an older parameter set.
        self._active_params: tuple | None = None
        # Last view range requested, so a completing tile can check
        # whether it's still relevant.
        self._current_view_range: tuple[float, float] | None = None
        # Fingerprint of the (params, cached-tile-set) most recently
        # handed to the spectrogram widget.  Rebuilding the 8 overlay
        # scatter plots is ~50–100 ms; skipping it when nothing
        # actually changed keeps panning smooth.
        self._last_applied_render: tuple | None = None
        # Background thread for the optional vowel-only post-stitch
        # overlay (expensive; runs off-thread to keep the UI alive).
        self._vowel_overlay_thread: _VowelOverlayThread | None = None

        # Save state tracking
        self._textgrid_path: str | None = None  # Current TextGrid save path
        self._is_dirty: bool = False  # True if unsaved changes exist
        self._last_points_dir: str | None = None  # Last directory used for point export/import
        self._current_formant_preset: str = 'female'  # Default formant preset (matches UI combo)

        # Global undo stack: list of ('annotation' | 'data_point') entries
        # Records the order of undoable operations across both systems
        self._global_undo_stack: list[str] = []
        self._max_global_undo = 100
        # Undone steps, last undone on top (same tags); any new action
        # clears it (and every subsystem's redo stack)
        self._global_redo_stack: list[str] = []
        self._is_undoing = False  # Flag to prevent re-pushing during undo / redo / cut / paste

        # Default tier names (from config or CLI --tiers)
        # Used when opening new files without an explicit TextGrid
        self._default_tier_names: list[str] = config['annotation'].get('default_tiers', [])

        # Spectrogram computation state
        self._spectrogram_thread: SpectrogramComputeThread | None = None
        self._spectrogram_debounce_timer: QTimer | None = None
        self._pending_spectrogram_range: tuple[float, float] | None = None

        # Speaker parameters cache (pitch floor/ceiling + what each plugin
        # formant method prepared for this file, by method id).
        # Estimated once on file load via a whole-file pre-pass so per-region
        # extractions don't depend on the visible window.
        # None = not yet computed. Empty dict = computed but estimation failed.
        self._speaker_params: dict | None = None
        self._speaker_thread: _EstimateSpeakerThread | None = None
        # Pending feature extractions waiting on speaker params
        self._pending_feature_extraction: tuple | None = None
        # What the user chose in each formant method's Options for this
        # recording, by method id (missing = nothing).
        self._method_options: dict[str, dict] = {}
        # Points-only display, by method id: the method's measurements at
        # points inside a tier's intervals replace the dense formant track.
        self._vowel_displays: dict[str, dict] = {}
        # Plugins' background work, kept alive until it ends
        self._plugin_jobs: list[QThread] = []

        # Review mode (File > Review a Results Table...): the panel lives in
        # a bottom dock, created on first use.  A row opened while its
        # recording is still loading parks its view here until
        # _compute_analysis has set the file up (it would reset the view).
        self._review_panel = None
        self._review_dock: QDockWidget | None = None
        self._analysis_starting = False
        self._pending_review_view: tuple | None = None
        # A folder (or a table) dropped on the window opens a review
        self.setAcceptDrops(True)

        self._setup_ui()
        self._setup_menus()
        self._setup_toolbar()
        self._setup_shortcuts()
        self._connect_signals()

        # Timer for updating cursor during playback
        self._playback_timer = QTimer()
        self._playback_timer.setInterval(30)  # ~33 fps
        self._playback_timer.timeout.connect(self._update_playback_cursor)

        # Connect playback finished signal (for thread-safe callback)
        self._playback_finished_signal.connect(self._on_playback_finished)

        # Auto-save timer (every 60 seconds)
        self._autosave_timer = QTimer()
        self._autosave_timer.setInterval(60000)  # 60 seconds
        self._autosave_timer.timeout.connect(self._auto_save)

        # Install event filter to catch key events for text input
        self.installEventFilter(self)

    def _setup_shortcuts(self):
        """Setup global keyboard shortcuts that work regardless of focus."""
        # Install event filter on application to catch Ctrl+Z/Cmd+Z globally
        from PyQt6.QtWidgets import QApplication
        QApplication.instance().installEventFilter(self)

    def _global_undo(self):
        """Handle global undo across all systems."""
        self._is_undoing = True
        try:
            while self._global_undo_stack:
                source = self._global_undo_stack.pop()

                if source == 'data_point':
                    done = self._spectrogram.undo_data_point()
                    if done:
                        self._status_bar.showMessage("Undo", 2000)
                elif source == 'annotation':
                    done = self._annotation_editor.undo()
                    if done:
                        self._annotations_edited()
                        self._status_bar.showMessage("Undo", 2000)
                elif source == 'audio_cut':
                    done = self._undo_audio_cut()
                elif source == 'audio_paste':
                    done = self._undo_audio_paste()
                else:
                    done = False
                if done:
                    self._global_redo_stack.append(source)
                    return
                # If undo failed, continue to try next item in stack
        finally:
            self._is_undoing = False

    def _global_redo(self):
        """Redo the last undone step (whichever system it was in)."""
        self._is_undoing = True
        try:
            while self._global_redo_stack:
                source = self._global_redo_stack.pop()

                if source == 'data_point':
                    done = self._spectrogram.redo_data_point()
                    if done:
                        self._status_bar.showMessage("Redo", 2000)
                elif source == 'annotation':
                    done = self._annotation_editor.redo()
                    if done:
                        self._annotations_edited()
                        self._status_bar.showMessage("Redo", 2000)
                elif source == 'audio_cut':
                    done = self._redo_audio_cut()
                elif source == 'audio_paste':
                    done = self._redo_audio_paste()
                else:
                    done = False
                if done:
                    self._push_global_undo(source)
                    return
                # Couldn't be redone: try the next one
        finally:
            self._is_undoing = False

    def _push_global_undo(self, source: str):
        self._global_undo_stack.append(source)
        if len(self._global_undo_stack) > self._max_global_undo:
            self._global_undo_stack.pop(0)

    def _record_action(self, source: str):
        """A new undoable action in ``source``: one undo step; nothing can be redone now."""
        self._push_global_undo(source)
        self._clear_redo()

    def _clear_redo(self):
        """Forget every undone step, in all systems."""
        self._global_redo_stack.clear()
        self._audio_redo_stack.clear()
        self._annotation_editor.clear_redo()
        self._spectrogram.clear_data_point_redo()

    def _update_edit_menu(self):
        """Undo / Redo enabled when there is something to undo / redo."""
        self._undo_action.setEnabled(bool(self._global_undo_stack))
        self._redo_action.setEnabled(bool(self._global_redo_stack))

    def _setup_ui(self):
        """Setup the main UI layout."""
        self.setWindowTitle("Ozen")
        self._set_window_icon()
        self.setMinimumSize(1200, 800)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 5)

        # Create splitter for waveform, spectrogram, and annotations
        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter)

        # Waveform widget
        self._waveform = WaveformWidget()
        splitter.addWidget(self._waveform)

        # Spectrogram widget
        self._spectrogram = SpectrogramWidget()
        splitter.addWidget(self._spectrogram)

        # Annotation editor widget
        self._annotation_editor = AnnotationEditorWidget()
        splitter.addWidget(self._annotation_editor)
        # An open .mzd document (ozen/mzd): the tiers are drawn from it and
        # the editor's actions become its edits
        self._doc = DocEditor(
            show=self._show_doc, changed=self._on_annotation_changed,
            message=self._doc_message, ask_who=self._doc_who,
            push_undo=self._annotation_editor.push_doc_undo)
        self._annotation_editor.doc_editor = self._doc

        # Set initial sizes (waveform:spectrogram:annotations ratio)
        splitter.setSizes([150, 450, 200])

        # Control panel
        controls = self._create_control_panel()
        layout.addWidget(controls)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready - Open an audio file to begin")

    def _create_control_panel(self) -> QWidget:
        """Create the control panel with track toggles and settings."""
        panel = QWidget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)

        # Spectrogram settings
        spec_group = QGroupBox("Spectrogram")
        spec_layout = QHBoxLayout(spec_group)

        # Wideband/Narrowband toggle (Narrowband default - shows harmonics better)
        self._bandwidth_combo = QComboBox()
        self._bandwidth_combo.addItems(['Narrowband', 'Wideband'])
        self._bandwidth_combo.setToolTip("Narrowband: better frequency resolution (shows harmonics)\nWideband: better time resolution")
        self._bandwidth_combo.currentTextChanged.connect(self._on_bandwidth_changed)
        spec_layout.addWidget(QLabel("Band:"))
        spec_layout.addWidget(self._bandwidth_combo)

        # Colormap
        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems(['grayscale', 'inferno', 'viridis'])
        self._colormap_combo.currentTextChanged.connect(self._spectrogram.set_colormap)
        spec_layout.addWidget(QLabel("Color:"))
        spec_layout.addWidget(self._colormap_combo)

        # Max frequency
        self._max_freq_combo = QComboBox()
        self._max_freq_combo.addItems(['5000 Hz', '7500 Hz', '10000 Hz'])
        self._max_freq_combo.setToolTip("Maximum frequency displayed on spectrogram")
        self._max_freq_combo.currentTextChanged.connect(self._on_max_freq_changed)
        spec_layout.addWidget(QLabel("Max:"))
        spec_layout.addWidget(self._max_freq_combo)

        layout.addWidget(spec_group)

        # Formant settings
        formant_group = QGroupBox("Formants")
        formant_layout = QHBoxLayout(formant_group)

        self._formant_preset_combo = QComboBox()
        self._formant_preset_combo.addItems(['Female', 'Male', 'Child'])
        self._formant_preset_combo.setToolTip(
            "Voice preset for Burg extraction (affects max formant frequency):\n"
            "Female: max 5500 Hz\nMale: max 5000 Hz\nChild: max 8000 Hz\n"
            "Used by Burg only."
        )
        self._formant_preset_combo.currentTextChanged.connect(self._on_formant_preset_changed)
        self._formant_preset_label = QLabel("Voice:")
        formant_layout.addWidget(self._formant_preset_label)

        # One slot holds either the Voice preset combo (Burg) or a plugin
        # method's Options button — swapping via a stacked widget keeps
        # the Method combo's position stable when the method changes.
        self._formant_slot = QStackedWidget()
        self._formant_slot.addWidget(self._formant_preset_combo)  # index 0
        if self._formant_methods:
            self._method_options_btn = QPushButton("Options…")
            self._method_options_btn.clicked.connect(self._open_method_options)
            self._formant_slot.addWidget(self._method_options_btn)  # index 1
        # Size the slot to the larger of the two children so it doesn't
        # jump when swapping.
        self._formant_slot.setSizePolicy(
            self._formant_preset_combo.sizePolicy()
        )
        formant_layout.addWidget(self._formant_slot)

        if self._formant_methods:
            self._formant_method_combo = QComboBox()
            self._formant_method_combo.addItem('Burg', 'burg')
            tip = "Formant extraction method:\nBurg: standard single-ceiling LPC"
            for m in self._formant_methods:
                self._formant_method_combo.addItem(m.label, m.id)
                tip += f"\n{m.label}: {m.description}" if m.description else ""
            self._formant_method_combo.setToolTip(tip)
            self._formant_method_combo.currentTextChanged.connect(self._on_formant_method_changed)
            formant_layout.addWidget(QLabel("Method:"))
            formant_layout.addWidget(self._formant_method_combo)

        layout.addWidget(formant_group)

        # =====================================================================
        # Backend selector - allows runtime switching of acoustic analysis engine
        # =====================================================================
        # Available backends (varies by installation):
        #   - Praatfan (slow): Pure Python implementation (MIT license, portable)
        #   - Praatfan (fast): Rust implementation praatfan_rust (MIT, fast)
        #   - Praatfan (GPL): Rust implementation praatfan_gpl (GPL)
        #   - Praat: Original Praat via parselmouth bindings (GPL, reference impl)
        # The 'Praat' option is always listed last since it requires GPL compliance.
        # Switching backends triggers automatic re-extraction of features.
        backend_group = QGroupBox("Backend")
        backend_layout = QHBoxLayout(backend_group)
        self._backend_combo = QComboBox()
        self._backend_combo.addItems(get_available_backends_display())
        self._backend_combo.setCurrentText(get_current_backend_display())
        self._backend_combo.setToolTip(
            "Acoustic analysis backend:\n"
            "Praatfan (slow): Pure Python (MIT)\n"
            "Praatfan (fast): Rust praatfan_rust (MIT)\n"
            "Praatfan (GPL): Rust praatfan_gpl (GPL)\n"
            "Praat: Original Praat bindings (GPL)"
        )
        self._backend_combo.currentTextChanged.connect(self._on_backend_changed)
        backend_layout.addWidget(self._backend_combo)
        layout.addWidget(backend_group)

        # Overlay toggles: pinned checkboxes + "More…" picker + chips.
        overlay_group = QGroupBox("Overlays")
        overlay_layout = QHBoxLayout(overlay_group)
        self._overlay_bar = OverlayBar(self._load_overlay_visibility())
        self._overlay_bar.visibility_changed.connect(self._on_overlay_toggled)
        for key, on in self._overlay_bar.visible().items():
            self._spectrogram.set_track_visible(key, on)
        overlay_layout.addWidget(self._overlay_bar)

        layout.addWidget(overlay_group)

        # Extract features button + time display (stacked vertically)
        right_panel = QVBoxLayout()
        self._extract_btn = QPushButton("Extract Features")
        self._extract_btn.setEnabled(False)
        self._extract_btn.clicked.connect(self._start_feature_extraction)
        right_panel.addWidget(self._extract_btn)
        self._time_label = QLabel("Time: 0.000s")
        right_panel.addWidget(self._time_label)

        layout.addStretch()
        layout.addLayout(right_panel)

        return panel

    def _set_window_icon(self):
        """Set the application window icon."""
        # Icons ship inside the package (ozen/resources/), so this works from
        # a source checkout and from an installed wheel alike.
        import pathlib
        package_dir = pathlib.Path(__file__).parent.parent
        icon_paths = [
            package_dir / "resources" / "ozen-icon.png",
            package_dir / "resources" / "ozen-icon-256.png",
        ]
        for icon_path in icon_paths:
            if icon_path.exists():
                self.setWindowIcon(QIcon(str(icon_path)))
                return

    def _setup_menus(self):
        """Setup menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Audio...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._open_file_dialog)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        # Annotation save/load
        import_textgrid = QAction("&Open TextGrid / .mzd...", self)
        import_textgrid.setToolTip("Open a Praat TextGrid or an annotation document (.mzd)")
        import_textgrid.triggered.connect(self._import_textgrid)
        file_menu.addAction(import_textgrid)

        save_textgrid = QAction("&Save", self)
        save_textgrid.setShortcut(QKeySequence.StandardKey.Save)
        save_textgrid.triggered.connect(self._save_textgrid)
        file_menu.addAction(save_textgrid)

        save_textgrid_as = QAction("Save &As...", self)
        save_textgrid_as.setShortcut("Ctrl+Shift+S")
        save_textgrid_as.triggered.connect(self._save_textgrid_as)
        file_menu.addAction(save_textgrid_as)

        self._export_doc_tg_action = QAction("Export Document as &TextGrid...", self)
        self._export_doc_tg_action.setToolTip("Write the open .mzd document's tiers as a Praat TextGrid")
        self._export_doc_tg_action.setEnabled(False)
        self._export_doc_tg_action.triggered.connect(self._export_doc_textgrid)
        file_menu.addAction(self._export_doc_tg_action)

        save_audio_as = QAction("Save A&udio As...", self)
        save_audio_as.triggered.connect(self._save_audio_as)
        file_menu.addAction(save_audio_as)

        file_menu.addSeparator()

        import_tsv = QAction("Import TS&V...", self)
        import_tsv.triggered.connect(self._import_tsv)
        file_menu.addAction(import_tsv)

        export_tsv = QAction("Export T&SV...", self)
        export_tsv.triggered.connect(self._export_tsv)
        file_menu.addAction(export_tsv)

        file_menu.addSeparator()

        import_points = QAction("Import &Point Information...", self)
        import_points.triggered.connect(self._import_points_tsv)
        file_menu.addAction(import_points)

        export_points = QAction("Export P&oint Information...", self)
        export_points.triggered.connect(self._export_points_tsv)
        file_menu.addAction(export_points)

        file_menu.addSeparator()
        review_action = QAction("&Review a Results Table...", self)
        review_action.setToolTip("Step through a results table (CSV/TSV with audio, time, values) "
                                 "one token at a time and flag the rows")
        review_action.triggered.connect(self._open_review_dialog)
        file_menu.addAction(review_action)
        review_folder_action = QAction("Review a &Folder...", self)
        review_folder_action.setToolTip("Review a folder holding a results table (review.csv / "
                                        "review.tsv, or its only table) and the recordings")
        review_folder_action.triggered.connect(self._open_review_folder_dialog)
        file_menu.addAction(review_folder_action)

        plugin_actions = load_plugins().actions
        if plugin_actions:
            file_menu.addSeparator()
        for action in plugin_actions:
            item = QAction(action.text, self)
            item.triggered.connect(lambda _=False, a=action: self._run_plugin_action(a))
            file_menu.addAction(item)

        file_menu.addSeparator()

        export_figure = QAction("Export &Figure...", self)
        export_figure.triggered.connect(self._export_figure)
        file_menu.addAction(export_figure)

        print_action = QAction("&Print...", self)
        print_action.setShortcut(QKeySequence.StandardKey.Print)
        print_action.triggered.connect(self._print_figure)
        file_menu.addAction(print_action)

        file_menu.addSeparator()

        load_config_action = QAction("Load &Config...", self)
        load_config_action.triggered.connect(self._load_config_dialog)
        file_menu.addAction(load_config_action)

        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Edit menu.  The keys themselves are handled in eventFilter (so a
        # text field keeps its own Ctrl+Z); these shortcuts only show in
        # the menu (WidgetShortcut: active only while the menu has focus).
        edit_menu = menubar.addMenu("&Edit")
        self._undo_action = QAction("&Undo", self)
        self._undo_action.setShortcuts(QKeySequence.keyBindings(QKeySequence.StandardKey.Undo))
        self._undo_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self._undo_action.triggered.connect(self._global_undo)
        edit_menu.addAction(self._undo_action)
        self._redo_action = QAction("&Redo", self)
        self._redo_action.setShortcuts(_redo_key_sequences())
        self._redo_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self._redo_action.triggered.connect(self._global_redo)
        edit_menu.addAction(self._redo_action)
        edit_menu.aboutToShow.connect(self._update_edit_menu)
        self._update_edit_menu()

        # View menu
        view_menu = menubar.addMenu("&View")

        zoom_in = QAction("Zoom &In", self)
        zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        zoom_in.triggered.connect(self._zoom_in)
        view_menu.addAction(zoom_in)

        zoom_out = QAction("Zoom &Out", self)
        zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        zoom_out.triggered.connect(self._zoom_out)
        view_menu.addAction(zoom_out)

        fit_view = QAction("&Fit to Window", self)
        fit_view.setShortcut("Ctrl+0")
        fit_view.triggered.connect(self._fit_view)
        view_menu.addAction(fit_view)

        view_menu.addSeparator()

        # Mirror the displays onto another screen (e.g. a projector
        # running pdfpc) while working in this window.
        self._mirror_window: MirrorWindow | None = None
        self._mirror_screen_name: str | None = None
        self._mirror_menu = view_menu.addMenu("&Mirror Displays To")
        self._mirror_menu.aboutToShow.connect(self._populate_mirror_menu)

        self._mirror_toggle_action = QAction("Show/Hide &Mirror", self)
        self._mirror_toggle_action.setShortcut("F5")
        self._mirror_toggle_action.triggered.connect(self._toggle_mirror)
        view_menu.addAction(self._mirror_toggle_action)

        self._mirror_fullscreen_action = QAction("Mirror F&ull Screen", self)
        self._mirror_fullscreen_action.setShortcut("Shift+F5")
        self._mirror_fullscreen_action.setCheckable(True)
        self._mirror_fullscreen_action.setEnabled(False)
        self._mirror_fullscreen_action.setToolTip(
            "Toggle the mirror between full screen and a window "
            "(or double-click the mirror)")
        self._mirror_fullscreen_action.triggered.connect(
            self._set_mirror_fullscreen)
        view_menu.addAction(self._mirror_fullscreen_action)

        self._mirror_freeze_action = QAction("F&reeze Mirror", self)
        self._mirror_freeze_action.setShortcut("F6")
        self._mirror_freeze_action.setCheckable(True)
        self._mirror_freeze_action.setEnabled(False)
        self._mirror_freeze_action.toggled.connect(self._set_mirror_frozen)
        view_menu.addAction(self._mirror_freeze_action)

        # The mirror asks not to take focus, but window managers (GNOME
        # Wayland) may give it focus anyway when it is clicked; the mirror
        # shortcuts must still reach us then.
        for action in (self._mirror_toggle_action,
                       self._mirror_fullscreen_action,
                       self._mirror_freeze_action):
            action.setShortcutContext(
                Qt.ShortcutContext.ApplicationShortcut)

        # Annotation menu
        annotation_menu = menubar.addMenu("&Annotation")

        add_tier = QAction("&Add Tier", self)
        add_tier.triggered.connect(self._add_tier)
        annotation_menu.addAction(add_tier)

        remove_tier = QAction("&Remove Tier", self)
        remove_tier.triggered.connect(self._remove_tier)
        annotation_menu.addAction(remove_tier)

        rename_tier = QAction("Re&name Tier...", self)
        rename_tier.triggered.connect(self._rename_tier)
        annotation_menu.addAction(rename_tier)

        annotation_menu.addSeparator()

        add_boundary = QAction("Add &Boundary (Enter)", self)
        add_boundary.triggered.connect(self._add_boundary_at_cursor)
        annotation_menu.addAction(add_boundary)

        remove_boundary = QAction("Remove Boun&dary (Delete)", self)
        remove_boundary.triggered.connect(self._remove_nearest_boundary)
        annotation_menu.addAction(remove_boundary)

        # Move linked boundaries (REVIEW_SPEC §10): dragging a boundary also
        # moves the other tiers' boundaries at the same time (within 1 ms)
        self._link_boundaries_action = QAction("Move &Linked Boundaries", self)
        self._link_boundaries_action.setCheckable(True)
        self._link_boundaries_action.setToolTip(
            "Dragging a boundary also moves the boundaries of the other tiers "
            "at the same time (e.g. a word's end and its last phone's end)")
        self._link_boundaries_action.setChecked(self._load_link_boundaries())
        self._link_boundaries_action.toggled.connect(self._set_link_boundaries)
        self._annotation_editor.link_boundaries = self._link_boundaries_action.isChecked()
        annotation_menu.addAction(self._link_boundaries_action)

        # A .mzd document's own actions (enabled while one is open)
        self._doc_menu = annotation_menu.addMenu("&Document (.mzd)")
        self._doc_menu.setEnabled(False)
        ratify = QAction("&Ratify Selected Times", self)
        ratify.setToolTip("A person checked the selected utterance's, word's or phone's times: mark them ratified")
        ratify.triggered.connect(self._doc_ratify)
        self._doc_menu.addAction(ratify)
        restore = QAction("Restore &Deleted Phone at Selection...", self)
        restore.triggered.connect(self._doc_restore)
        self._doc_menu.addAction(restore)
        place = QAction("&Place Untimed Word / Phone at Selection...", self)
        place.triggered.connect(self._doc_place)
        self._doc_menu.addAction(place)
        self._doc_menu.addSeparator()
        who = QAction("Editor &Name...", self)
        who.setToolTip("The name edits are logged under in the document")
        who.triggered.connect(lambda: self._doc_who(ask=True))
        self._doc_menu.addAction(who)
        log = QAction("Edit &Log...", self)
        log.triggered.connect(self._doc_show_log)
        self._doc_menu.addAction(log)

        annotation_menu.addSeparator()

        play_interval = QAction("&Play Interval", self)
        play_interval.setShortcut("P")
        play_interval.triggered.connect(self._play_interval_at_cursor)
        annotation_menu.addAction(play_interval)

    def _setup_toolbar(self):
        """Setup toolbar with prominent playback buttons."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)

        # Open file button
        open_btn = QPushButton("Open")
        open_btn.clicked.connect(self._open_file_dialog)
        open_btn.setToolTip("Open audio file (Ctrl+O)")
        toolbar.addWidget(open_btn)

        toolbar.addSeparator()

        # Playback controls - larger, more prominent buttons
        self._play_btn = QPushButton("▶ Play")
        self._play_btn.clicked.connect(self._toggle_playback)
        self._play_btn.setEnabled(False)
        self._play_btn.setToolTip("Play/Pause (Space)")
        self._play_btn.setMinimumWidth(80)
        toolbar.addWidget(self._play_btn)

        self._stop_btn = QPushButton("■ Stop")
        self._stop_btn.clicked.connect(self._stop_playback)
        self._stop_btn.setEnabled(False)
        self._stop_btn.setToolTip("Stop (Escape)")
        self._stop_btn.setMinimumWidth(70)
        toolbar.addWidget(self._stop_btn)

        # Silence before each playback, for outputs that wake up slowly
        # (a monitor's or projector's HDMI/DisplayPort audio).  Follows
        # the mirror (on when it is shown on another screen) until the
        # user sets it by hand.
        self._lead_in_check = QCheckBox("Lead-in")
        self._lead_in_check.setToolTip(
            f"Play {config['playback'].get('lead_in', 0.0):g} s of silence "
            "before each playback, so a monitor or projector's audio has "
            "time to wake up and doesn't cut off the start.\n"
            "On automatically while mirroring to another screen.")
        self._lead_in_manual = False
        self._lead_in_check.toggled.connect(self._on_lead_in_toggled)
        self._lead_in_check.clicked.connect(self._on_lead_in_clicked)
        toolbar.addWidget(self._lead_in_check)

        toolbar.addSeparator()

        # Navigation controls
        nav_left_btn = QPushButton("◀")
        nav_left_btn.clicked.connect(self._pan_left)
        nav_left_btn.setToolTip("Pan left (←)")
        nav_left_btn.setMaximumWidth(40)
        toolbar.addWidget(nav_left_btn)

        nav_right_btn = QPushButton("▶")
        nav_right_btn.clicked.connect(self._pan_right)
        nav_right_btn.setToolTip("Pan right (→)")
        nav_right_btn.setMaximumWidth(40)
        toolbar.addWidget(nav_right_btn)

        toolbar.addSeparator()

        # Zoom controls
        zoom_in_btn = QPushButton("+ Zoom In")
        zoom_in_btn.clicked.connect(self._zoom_in)
        zoom_in_btn.setToolTip("Zoom in (↑ or Ctrl++)")
        toolbar.addWidget(zoom_in_btn)

        zoom_out_btn = QPushButton("− Zoom Out")
        zoom_out_btn.clicked.connect(self._zoom_out)
        zoom_out_btn.setToolTip("Zoom out (↓ or Ctrl+-)")
        toolbar.addWidget(zoom_out_btn)

        zoom_sel_btn = QPushButton("Zoom Sel")
        zoom_sel_btn.clicked.connect(self._zoom_to_selection)
        zoom_sel_btn.setToolTip("Zoom to selection (Z)")
        toolbar.addWidget(zoom_sel_btn)

        fit_btn = QPushButton("Fit All")
        fit_btn.clicked.connect(self._fit_view)
        fit_btn.setToolTip("Fit to window (Ctrl+0)")
        toolbar.addWidget(fit_btn)

        # Playback amplification slider
        toolbar.addWidget(QLabel(" Amp:"))
        from PyQt6.QtWidgets import QSlider
        self._amp_slider = QSlider(Qt.Orientation.Horizontal)
        self._amp_slider.setRange(0, 300)   # 0–300 maps to 0.0x–3.0x
        self._amp_slider.setValue(100)       # 1.0x default
        self._amp_slider.setFixedWidth(80)
        self._amp_slider.setToolTip("Playback amplification (1.0x)")
        self._amp_slider.valueChanged.connect(self._on_amp_changed)
        toolbar.addWidget(self._amp_slider)
        self._amp_label = QLabel("1.0x")
        self._amp_label.setFixedWidth(30)
        toolbar.addWidget(self._amp_label)

    def _connect_signals(self):
        """Connect widget signals."""
        # Synchronize view ranges between all views
        self._waveform.time_range_changed.connect(self._sync_from_waveform)
        self._spectrogram.time_range_changed.connect(self._sync_from_spectrogram)
        self._annotation_editor.time_range_changed.connect(self._sync_from_annotations)

        # Update cursor between views
        self._waveform.cursor_moved.connect(self._on_cursor_moved)
        self._spectrogram.cursor_moved.connect(self._on_cursor_moved)
        self._annotation_editor.cursor_moved.connect(self._on_cursor_moved)

        # Sync selection between views
        self._waveform.selection_changed.connect(self._sync_selection_from_waveform)
        self._spectrogram.selection_changed.connect(self._sync_selection_from_spectrogram)
        self._annotation_editor.selection_changed.connect(self._sync_selection_from_annotations)

        # Click on selection to play
        self._waveform.selection_clicked.connect(self._play_selection)
        self._spectrogram.selection_clicked.connect(self._play_selection)
        self._annotation_editor.selection_clicked.connect(self._play_selection)

        # Annotation-specific signals
        self._annotation_editor.interval_play_requested.connect(self._play_interval)

        # Track annotation changes for global undo stack
        self._annotation_editor.boundary_added.connect(self._on_annotation_changed)
        self._annotation_editor.boundary_removed.connect(self._on_annotation_changed)
        # A drag moves step by step (dirty only); its end is one undo step
        self._annotation_editor.boundary_moved.connect(self._annotations_edited)
        self._annotation_editor.boundary_move_committed.connect(self._on_annotation_changed)
        self._annotation_editor.text_edit_finished.connect(self._on_annotation_changed)

        # Track text changes for dirty state only (not undo - that's handled by text_edit_finished)
        self._annotation_editor.interval_text_changed.connect(self._annotations_edited)

        # Data point integration
        self._spectrogram.point_added.connect(self._on_data_point_changed)
        self._spectrogram.point_removed.connect(self._on_data_point_changed)
        self._spectrogram.point_moved.connect(self._on_data_point_changed)

        # Player callbacks
        # Position updates are handled by _playback_timer polling current_time
        # Use signal for thread-safe callback from audio thread
        self._player.set_finished_callback(lambda: self._playback_finished_signal.emit())

    def _sync_selection_from_waveform(self, start: float, end: float):
        """Sync selection from waveform to other views."""
        self._spectrogram.blockSignals(True)
        self._annotation_editor.blockSignals(True)
        self._spectrogram.set_selection(start, end)
        self._annotation_editor.set_selection(start, end)
        self._spectrogram.blockSignals(False)
        self._annotation_editor.blockSignals(False)

    def _sync_selection_from_spectrogram(self, start: float, end: float):
        """Sync selection from spectrogram to other views."""
        self._waveform.blockSignals(True)
        self._annotation_editor.blockSignals(True)
        self._waveform.set_selection(start, end)
        self._annotation_editor.set_selection(start, end)
        self._waveform.blockSignals(False)
        self._annotation_editor.blockSignals(False)

    def _sync_selection_from_annotations(self, start: float, end: float):
        """Sync selection from annotations to other views."""
        self._waveform.blockSignals(True)
        self._spectrogram.blockSignals(True)
        self._waveform.set_selection(start, end)
        self._spectrogram.set_selection(start, end)
        self._waveform.blockSignals(False)
        self._spectrogram.blockSignals(False)

    def _sync_from_waveform(self, start: float, end: float):
        """Sync time range from waveform to other views."""
        self._spectrogram.blockSignals(True)
        self._annotation_editor.blockSignals(True)
        self._spectrogram.set_x_range(start, end)
        self._annotation_editor.set_x_range(start, end)
        self._spectrogram.blockSignals(False)
        self._annotation_editor.blockSignals(False)

        # Check if we need to compute/hide spectrogram based on view duration
        self._check_spectrogram_threshold(start, end)

    def _sync_from_spectrogram(self, start: float, end: float):
        """Sync time range from spectrogram to other views."""
        self._waveform.blockSignals(True)
        self._annotation_editor.blockSignals(True)
        self._waveform.setXRange(start, end, padding=0)
        self._annotation_editor.set_x_range(start, end)
        self._waveform.blockSignals(False)
        self._annotation_editor.blockSignals(False)

        # Check if we need to compute/hide spectrogram based on view duration
        self._check_spectrogram_threshold(start, end)

    def _sync_from_annotations(self, start: float, end: float):
        """Sync time range from annotations to other views."""
        self._waveform.blockSignals(True)
        self._spectrogram.blockSignals(True)
        self._waveform.setXRange(start, end, padding=0)
        self._spectrogram.set_x_range(start, end)
        self._waveform.blockSignals(False)
        self._spectrogram.blockSignals(False)

        # Check if we need to compute/hide spectrogram based on view duration
        self._check_spectrogram_threshold(start, end)

    def _check_spectrogram_threshold(self, start: float, end: float):
        """Check if spectrogram should be computed or hidden based on view duration.

        When the visible view is ≤ the threshold (default 60s), schedules
        spectrogram computation for that region (debounced). When the view
        is > threshold, shows a placeholder message instead.

        Uses caching with two checks:
        1. Coverage: if existing spectrogram covers >80% of the visible region
        2. Resolution: if user has zoomed in >2x, recompute at higher resolution

        Uses debouncing: waits 200ms after user stops panning before computing.
        """
        if not self._current_file_path or self._audio_data is None:
            return

        view_duration = end - start
        max_view_duration = config['analysis'].get('spectrogram_max_view_duration', 60.0)

        if view_duration <= max_view_duration:
            # View is within threshold - check if we need to compute spectrogram
            current_range = self._spectrogram.get_spectrogram_time_range()

            needs_computation = False
            if not self._spectrogram.has_spectrogram():
                needs_computation = True
            elif current_range is not None:
                spec_start, spec_end = current_range
                spec_duration = spec_end - spec_start

                # Check 1: Coverage - does current spectrogram cover visible region?
                overlap_start = max(start, spec_start)
                overlap_end = min(end, spec_end)
                overlap = max(0, overlap_end - overlap_start)
                coverage = overlap / view_duration if view_duration > 0 else 0

                # Check 2: Resolution - is user zoomed in significantly?
                # If spectrogram covers much more than visible, it's being stretched
                zoom_ratio = spec_duration / view_duration if view_duration > 0 else 1

                # Recompute if:
                # - Coverage is less than 80%, OR
                # - Zoomed in more than 2x (spectrogram would be pixelated)
                if coverage < 0.8 or zoom_ratio > 2.0:
                    needs_computation = True

            if needs_computation:
                # Schedule debounced computation
                self._schedule_spectrogram_computation(start, end)
        else:
            # View is too wide - show placeholder and cancel any pending computation
            self._cancel_spectrogram_computation()
            self._spectrogram.show_placeholder("Zoom in for spectrogram")

    def _schedule_spectrogram_computation(self, start: float, end: float):
        """Schedule spectrogram computation with debouncing.

        Waits 200ms after user stops panning before starting computation.
        This prevents computing spectrograms during rapid pan/zoom.
        """
        # Minimum duration for spectrogram (need enough samples for FFT window)
        min_duration = 0.1  # 100ms minimum

        view_duration = end - start
        if view_duration < min_duration:
            # View too small for meaningful spectrogram
            return

        # Add padding for smoother panning (20% on each side for more coverage)
        padding = view_duration * 0.2
        padded_start = max(0, start - padding)
        padded_end = min(self._audio_data.duration, end + padding)

        self._pending_spectrogram_range = (padded_start, padded_end)

        # Cancel existing timer
        if self._spectrogram_debounce_timer is not None:
            self._spectrogram_debounce_timer.stop()

        # Don't schedule if already computing the same range
        if (self._spectrogram_thread is not None and
            self._spectrogram_thread.isRunning() and
            self._spectrogram_thread.start_time == padded_start and
            self._spectrogram_thread.end_time == padded_end):
            return

        # Create debounce timer (200ms delay)
        self._spectrogram_debounce_timer = QTimer()
        self._spectrogram_debounce_timer.setSingleShot(True)
        self._spectrogram_debounce_timer.timeout.connect(self._start_spectrogram_computation)
        self._spectrogram_debounce_timer.start(200)

    def _cancel_spectrogram_computation(self):
        """Cancel any pending spectrogram computation."""
        if self._spectrogram_debounce_timer is not None:
            self._spectrogram_debounce_timer.stop()
            self._spectrogram_debounce_timer = None
        self._pending_spectrogram_range = None

    def _start_spectrogram_computation(self):
        """Start background spectrogram computation."""
        if self._pending_spectrogram_range is None:
            return

        start, end = self._pending_spectrogram_range

        # Don't start if already computing
        if self._spectrogram_thread is not None and self._spectrogram_thread.isRunning():
            # Re-schedule to run after current computation
            self._spectrogram_debounce_timer = QTimer()
            self._spectrogram_debounce_timer.setSingleShot(True)
            self._spectrogram_debounce_timer.timeout.connect(self._start_spectrogram_computation)
            self._spectrogram_debounce_timer.start(100)
            return

        # Get current settings
        bandwidth = self._bandwidth_combo.currentText()
        window_length = 0.005 if bandwidth == 'Wideband' else 0.025
        max_freq = self._get_max_frequency()

        self._status_bar.showMessage("Computing spectrogram...")

        # Start background thread (uses _extraction_path so post-edit
        # mutations land on the working temp file naturally)
        self._spectrogram_thread = SpectrogramComputeThread(
            self._extraction_path,
            window_length=window_length,
            max_frequency=max_freq,
            start_time=start,
            end_time=end
        )
        self._spectrogram_thread.finished.connect(self._on_spectrogram_computed)
        self._spectrogram_thread.error.connect(self._on_spectrogram_error)
        self._spectrogram_thread.start()

    def _on_spectrogram_computed(self, result: tuple):
        """Handle completed spectrogram computation."""
        times, freqs, spec_db, start, end = result

        # Check if view has changed significantly since we started
        current_start, current_end = self._waveform.get_view_range()
        view_duration = current_end - current_start
        max_view_duration = config['analysis'].get('spectrogram_max_view_duration', 60.0)

        # Only apply if view is still within threshold
        if view_duration <= max_view_duration:
            self._spectrogram.set_spectrogram(times, freqs, spec_db)
            self._status_bar.showMessage(
                f"Spectrogram ready ({end - start:.1f}s)", 2000
            )

            # Also extract features for this region.  The tile cache
            # coalesces duplicate requests, so calling this
            # unconditionally is safe.
            self._start_feature_extraction_for_view(start, end)
        else:
            self._status_bar.showMessage("", 0)

        # Check if there's a new pending range that needs computation
        if self._pending_spectrogram_range is not None:
            pending_start, pending_end = self._pending_spectrogram_range
            if pending_start != start or pending_end != end:
                # New range requested, schedule computation
                self._schedule_spectrogram_computation(
                    current_start, current_end
                )

    def _on_spectrogram_error(self, error_msg: str):
        """Handle spectrogram computation error."""
        self._status_bar.showMessage("Spectrogram computation failed", 3000)
        print(f"Spectrogram error: {error_msg}")

    def _on_cursor_moved(self, time: float):
        """Handle cursor movement."""
        self._time_label.setText(f"Time: {time:.3f}s")
        # Block signals to prevent recursion
        self._waveform.blockSignals(True)
        self._spectrogram.blockSignals(True)
        self._annotation_editor.blockSignals(True)
        self._waveform.set_cursor_position(time)
        self._spectrogram.set_cursor_position(time)
        self._annotation_editor.set_cursor_position(time)
        self._waveform.blockSignals(False)
        self._spectrogram.blockSignals(False)
        self._annotation_editor.blockSignals(False)

    def _open_file_dialog(self):
        """Open file dialog to select audio file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            "",
            "Audio Files (*.wav *.flac *.ogg *.mp3);;All Files (*)"
        )
        if file_path:
            self._load_audio_file(file_path)

    def _load_audio_file(self, file_path: str) -> bool:
        """Load and analyze an audio file; False when it couldn't be loaded."""
        try:
            self._status_bar.showMessage(f"Loading {Path(file_path).name}...")

            # New file invalidates anything carried over from the
            # previous one (clipboard, working temp, audio-dirty
            # flag, audio undo).  TextGrid undo is handled below.
            self._cleanup_working_file()
            self._is_audio_dirty = False
            self._audio_clipboard = None
            self._audio_undo_stack.clear()
            self._audio_redo_stack.clear()

            # Reset state for new file
            self._current_file_path = file_path
            self._textgrid_path = None
            self._is_dirty = False
            self._global_undo_stack.clear()
            self._clear_redo()
            self._features = None
            self._drop_speaker_estimation()
            self._pending_feature_extraction = None
            self._method_options = {}
            self._vowel_displays = {}
            self._update_method_options_button()
            self._spectrogram.set_vowel_rows(None, None)
            # New file → drop the entire tile cache.  The params key
            # includes the path + mtime, but an explicit clear is
            # cheaper than waiting for invalidate_except on the next
            # extraction and also frees memory immediately.
            self._feature_cache.invalidate_except(None)
            self._active_params = None
            self._current_view_range = None
            self._last_applied_render = None

            # Clear data points from previous file
            self._spectrogram.clear_data_points()

            # Load audio
            self._audio_data = load_audio(file_path)
            self._player.set_audio_data(self._audio_data)
            self._analysis_starting = True

            # Set audio duration and frequency range for spectrogram
            # This also sets the initial view to full audio and clears any previous spectrogram
            self._spectrogram.set_audio_duration(
                self._audio_data.duration,
                max_frequency=self._get_max_frequency()
            )

            # Display waveform (this also sets waveform view to full duration)
            self._waveform.set_audio_data(self._audio_data)

            # Initialize annotations with default tiers (from config/CLI or fallback)
            self._close_doc()
            self._annotations = AnnotationSet(duration=self._audio_data.duration)
            tier_names = self._default_tier_names if self._default_tier_names else ["Annotation"]
            for name in tier_names:
                self._annotations.add_tier(name)
            self._annotation_editor.set_annotations(self._annotations)
            self._annotation_editor.set_x_range(0, self._audio_data.duration)
            self._refresh_spectrogram_annotations()

            # Update window title
            self._update_window_title()

            self._status_bar.showMessage("Computing spectrogram...")
            QTimer.singleShot(10, lambda: self._compute_analysis(file_path))

            # Kick off the speaker pre-pass in the background right after
            # loading.  It's expensive (whole-file pass) but runs in a
            # QThread so the UI stays responsive.  Doing it eagerly here
            # means the user rarely waits: by the time they pick a plugin's
            # method, the cached params are ready.
            if self._formant_methods:
                QTimer.singleShot(200, self._ensure_speaker_estimation)
            return True

        except Exception as e:
            self._analysis_starting = False
            self._pending_review_view = None
            QMessageBox.critical(self, "Error", f"Failed to load audio: {e}")
            self._status_bar.showMessage("Error loading file")
            return False

    # ------------------------------------------------------------------
    # Overlays

    _OVERLAY_SETTINGS_KEY = "overlays/visible"

    @staticmethod
    def _settings():
        from PyQt6.QtCore import QSettings
        return QSettings("Ozen", "Ozen")

    _LINK_BOUNDARIES_KEY = "annotation/link_boundaries"

    def _load_link_boundaries(self) -> bool:
        """Move linked boundaries: last session's choice, default on."""
        try:
            v = self._settings().value(self._LINK_BOUNDARIES_KEY, True)
        except Exception:
            return True
        return v.lower() != 'false' if isinstance(v, str) else bool(v)

    def _set_link_boundaries(self, on: bool):
        self._annotation_editor.link_boundaries = on
        try:
            self._settings().setValue(self._LINK_BOUNDARIES_KEY, on)
        except Exception:
            pass
        self._status_bar.showMessage(
            "Linked boundaries move together" if on else "Boundaries move on their own tier only", 2000)

    def _load_overlay_visibility(self) -> dict[str, bool]:
        """Last session's overlay choice, else the registry defaults."""
        visible = overlay_registry.default_visible()
        try:
            saved = self._settings().value(self._OVERLAY_SETTINGS_KEY)
        except Exception:
            saved = None
        if saved is not None:
            if isinstance(saved, str):
                saved = [k for k in saved.split(',') if k]
            keys = set(saved or [])
            visible = {k: k in keys for k in visible}
        return visible

    def _on_overlay_toggled(self, key: str, on: bool):
        self._spectrogram.set_track_visible(key, on)
        try:
            self._settings().setValue(
                self._OVERLAY_SETTINGS_KEY,
                ','.join(self._overlay_bar.visible_keys()))
        except Exception:
            pass

    def _update_overlay_availability(self, features):
        self._overlay_bar.set_available({
            spec.key: spec.available(features)
            for spec in overlay_registry.all_overlays()
        })

    # ------------------------------------------------------------------
    # Plugin formant methods

    def _formant_method(self) -> str:
        """The chosen method's id ('burg' when no plugin adds others)."""
        return self._formant_method_combo.currentData() if self._formant_methods else 'burg'

    def _prepared(self, method_id: str) -> dict:
        """What the method's whole-file ``prepare`` returned ({} = nothing yet)."""
        return ((self._speaker_params or {}).get('prepared') or {}).get(method_id) or {}

    def _method_settings(self, method_id: str) -> dict:
        return get_method(method_id).settings(
            self._prepared(method_id), self._method_options.get(method_id, {}))

    def _run_plugin_action(self, action):
        try:
            action.run(PluginHost(self, action.method_id))
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Plugin error", f"{action.text.replace('&', '')} {e}")

    def _run_plugin_job(self, job: PoolJob, on_done, on_error):
        job.result_ready.connect(on_done)
        job.error.connect(on_error)
        self._keep_until_done(job)
        job.start()

    def _keep_until_done(self, job: QThread):
        """Hold a reference to a running thread, which must outlive its work."""
        def ended():
            job.wait()    # really over, so dropping it is safe
            if job in self._plugin_jobs:
                self._plugin_jobs.remove(job)
        self._plugin_jobs.append(job)
        job.finished.connect(ended)

    def _ensure_speaker_estimation(self):
        """Start the speaker pre-pass if it hasn't already run for this file.

        Idempotent: safe to call from multiple trigger points (file load when
        plugins add formant methods, method-combo switch, or a plugin's
        dialog).
        """
        if not self._current_file_path:
            return
        if self._speaker_params is not None:
            return  # already computed (or failed) for this file
        if self._speaker_thread is not None and self._speaker_thread.isRunning():
            return  # already running
        self._status_bar.showMessage("Running speaker pre-pass...")
        self._speaker_thread = _EstimateSpeakerThread(
            self._extraction_path, {k: dict(v) for k, v in self._method_options.items()})
        self._speaker_thread.result_ready.connect(self._on_speaker_params_ready)
        self._speaker_thread.error.connect(self._on_speaker_params_error)
        self._speaker_thread.start()

    def _drop_speaker_estimation(self):
        """Forget the pre-pass: another recording, or options it depends on
        changed.  One still running is left to finish unheard, so its result
        can't be taken for the new one's."""
        self._speaker_params = None
        thread, self._speaker_thread = self._speaker_thread, None
        if thread is not None and thread.isRunning():
            for sig in (thread.result_ready, thread.error):
                try:
                    sig.disconnect()
                except (TypeError, RuntimeError):
                    pass
            self._keep_until_done(thread)

    def _update_method_options_button(self):
        method_id = self._formant_method()
        if method_id == 'burg':
            return
        self._method_options_btn.setText(get_method(method_id).options_label(
            self._prepared(method_id), self._method_options.get(method_id, {})))

    def _on_speaker_params_ready(self, params: dict):
        """Cache speaker params and flush any pending feature extraction."""
        self._speaker_params = params or {}
        self._update_method_options_button()
        messages = [m for m in (method.prepared_message(self._prepared(method.id))
                                for method in self._formant_methods) if m]
        if messages:
            self._status_bar.showMessage(" — ".join(text for text, _ in messages),
                                         max(ms for _, ms in messages))
        else:
            self._status_bar.showMessage("Speaker pre-pass done", 4000)
        self._flush_pending_feature_extraction()

    def _on_speaker_params_error(self, msg: str):
        """Proceed with defaults on estimation failure."""
        self._speaker_params = {}
        self._status_bar.showMessage(
            f"Speaker pre-pass failed ({msg}); using defaults", 6000
        )
        self._flush_pending_feature_extraction()

    def _open_method_options(self):
        """Open the chosen formant method's options dialog."""
        if not self._current_file_path or self._formant_method() == 'burg':
            return
        method = get_method(self._formant_method())
        # Make sure the pre-pass has been kicked off so the dialog can show
        # what it estimated.
        self._ensure_speaker_estimation()
        options = self._method_options.get(method.id, {})
        display = self._vowel_displays.get(method.id)
        try:
            chosen = method.edit_options(PluginHost(self, method.id), dict(options),
                                         dict(display) if display else None)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Plugin error", f"{method.label} options: {e}")
            return
        if chosen is None:
            return
        new_options, new_display = chosen
        options_changed = new_options != options
        display_changed = (new_display or None) != display
        if not options_changed and not display_changed:
            return
        self._method_options[method.id] = new_options
        if method.prepare_key(new_options) != method.prepare_key(options):
            self._drop_speaker_estimation()
            self._ensure_speaker_estimation()
        self._update_method_options_button()
        if new_display:
            self._vowel_displays[method.id] = new_display
        else:
            self._vowel_displays.pop(method.id, None)
        # Any stashed rows are stale now: mode may have flipped off,
        # or settings (tier / points / pattern) may have changed.
        self._spectrogram.set_vowel_rows(None, None)
        msg_bits = []
        if options_changed:
            msg_bits.append("options")
        if display_changed:
            msg_bits.append("points-only display " + ("on" if new_display else "off"))
        self._status_bar.showMessage(
            f"{method.label} " + ", ".join(msg_bits) + "; re-extracting..."
        )
        # Re-extract so the new settings take effect.  The tile cache
        # dedupes and coalesces so triggering unconditionally is safe.
        if self._audio_data is not None:
            self._start_feature_extraction()

    def _flush_pending_feature_extraction(self):
        pending = self._pending_feature_extraction
        self._pending_feature_extraction = None
        if pending is not None:
            self._start_feature_extraction_for_view(*pending)

    def _on_bandwidth_changed(self, bandwidth: str):
        """Handle wideband/narrowband toggle."""
        if self._current_file_path:
            self._recompute_spectrogram()

    def _on_max_freq_changed(self, freq_str: str):
        """Handle max frequency change."""
        if self._current_file_path:
            self._recompute_spectrogram()

    def _get_max_frequency(self) -> float:
        """Get the currently selected max frequency in Hz."""
        freq_str = self._max_freq_combo.currentText()
        # Parse "5000 Hz" -> 5000.0
        return float(freq_str.replace(' Hz', ''))

    def _on_formant_preset_changed(self, preset: str):
        """Handle formant preset change (Burg only — affects max_formant)."""
        self._current_formant_preset = preset.lower()

        # Preset is Burg-only; under a plugin's method it's a no-op.
        if self._formant_method() != 'burg':
            self._status_bar.showMessage(
                f"Voice preset changed to {preset} (used by Burg only)."
            )
            return

        # Auto re-extract the visible view if features were already
        # loaded.  Tile cache keeps this cheap even on large files.
        if self._features is not None and self._audio_data is not None:
            self._status_bar.showMessage(
                f"Voice preset: {preset}. Re-extracting features..."
            )
            self._start_feature_extraction()
        else:
            self._status_bar.showMessage(f"Voice preset: {preset}.")

    def _on_formant_method_changed(self, method: str):
        """Handle formant method change (Burg / a plugin's)."""
        method_id = self._formant_method()
        is_plugin = method_id != 'burg'
        if is_plugin:
            tip = get_method(method_id).options_tip
            self._method_options_btn.setToolTip(tip)
            self._method_options_btn.setEnabled(bool(tip))
            self._update_method_options_button()
        # Swap the slot contents: index 0 = Voice preset combo, 1 = Options btn.
        self._formant_slot.setCurrentIndex(1 if is_plugin else 0)
        # Hide the "Voice:" label under a plugin's method — it doesn't apply.
        self._formant_preset_label.setVisible(not is_plugin)
        # Kick off speaker pre-pass lazily on first switch to such a method
        if is_plugin and self._current_file_path:
            self._ensure_speaker_estimation()
        # The formants on screen belong to the other method: take them off
        # now, so nothing stale shows while the new ones are computed (the
        # re-render below puts them back at once if they're already cached).
        self._clear_formants_on_screen()
        # Auto re-extract the visible view whenever the method changes;
        # the tile cache means even a long file only re-extracts visible
        # tiles (plus one prefetch on each side).
        if self._features is not None and self._audio_data is not None:
            self._status_bar.showMessage(
                f"Formant method: {method}. Re-extracting features..."
            )
            self._start_feature_extraction()
        else:
            self._status_bar.showMessage(f"Formant method: {method}.")

    def _clear_formants_on_screen(self) -> None:
        """Blank F1-F4 / B1-B4 (and vowel rows) on screen; force the next render."""
        self._last_applied_render = None
        self._spectrogram.set_vowel_rows(None, None)
        f = self._features
        if f is None or len(f.times) == 0:
            return
        n = len(f.times)
        shown = copy.copy(f)
        shown.formants = {k: np.full(n, np.nan) for k in ('F1', 'F2', 'F3', 'F4')}
        shown.bandwidths = {k: np.full(n, np.nan) for k in ('B1', 'B2', 'B3', 'B4')}
        self._features = shown
        self._spectrogram.set_features(shown)

    def _on_backend_changed(self, backend: str):
        """Handle acoustic analysis backend change.

        Called when user selects a different backend from the dropdown.
        Switches the praatfan backend and automatically re-extracts features
        if a file is loaded and short enough for auto-extraction.

        Args:
            backend: Display name of the selected backend (e.g., 'praatfan', 'praat')
        """
        if switch_backend(backend):
            self._status_bar.showMessage(f"Switched to {backend} backend")
            # Re-extract the visible view if features were already
            # loaded.  Backend change bumps the params key, so the old
            # tile cache for this file is dropped on the next call.
            if self._features is not None and self._audio_data is not None:
                self._status_bar.showMessage(
                    f"Backend changed to {backend}. Re-extracting features..."
                )
                self._start_feature_extraction()
        else:
            # Backend switch failed (backend not available)
            self._status_bar.showMessage(f"Failed to switch to {backend} backend")
            # Reset combo to show the actual current backend
            # Block signals to prevent recursive call
            self._backend_combo.blockSignals(True)
            self._backend_combo.setCurrentText(get_current_backend_display())
            self._backend_combo.blockSignals(False)

    def _recompute_spectrogram(self):
        """Recompute spectrogram with current settings (for visible view)."""
        if not self._current_file_path:
            return

        # Clear current spectrogram to force recomputation
        self._spectrogram.clear_spectrogram()

        # Get visible view range
        start, end = self._waveform.get_view_range()
        view_duration = end - start

        # Get max view duration threshold from config
        max_view_duration = config['analysis'].get('spectrogram_max_view_duration', 60.0)

        if view_duration > max_view_duration:
            self._spectrogram.show_placeholder("Zoom in for spectrogram")
        else:
            # Use async computation
            self._schedule_spectrogram_computation(start, end)

    def _compute_analysis(self, file_path: str):
        """Initialize analysis for loaded audio file - all computation is async."""
        # A review row opened during the load: show its view instead of the whole file
        pending_view = self._pending_review_view
        self._pending_review_view = None
        self._analysis_starting = False
        try:
            # Get max view duration threshold from config
            max_view_duration = config['analysis'].get('spectrogram_max_view_duration', 60.0)

            # Enable playback and feature extraction
            self._play_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
            self._extract_btn.setEnabled(True)
            self._extract_btn.setText("Extract Features")

            # Check if file is too long for immediate spectrogram
            if self._audio_data.duration > max_view_duration:
                # Show placeholder - spectrogram will be computed when zoomed in
                self._spectrogram.show_placeholder("Zoom in for spectrogram")
                self._status_bar.showMessage(
                    f"Loaded: {Path(file_path).name} "
                    f"({self._audio_data.duration:.2f}s) - Zoom to ≤{max_view_duration:.0f}s for spectrogram"
                )
            elif pending_view is not None:
                # The view change computes the spectrogram (and features) for it
                self._status_bar.showMessage(f"Loaded: {Path(file_path).name}")
            else:
                # File is short enough - compute spectrogram async for entire file
                self._status_bar.showMessage(
                    f"Loaded: {Path(file_path).name} - Computing spectrogram..."
                )
                # Set the view to show the whole file
                self._waveform.setXRange(0, self._audio_data.duration, padding=0)
                # Schedule async spectrogram computation (no debounce for initial load)
                self._pending_spectrogram_range = (0, self._audio_data.duration)
                self._start_spectrogram_computation()

                # Auto-extract features for files under 60 seconds
                QTimer.singleShot(100, self._start_feature_extraction)

            if pending_view is not None:
                self._apply_review_view(*pending_view)

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Analysis failed: {e}")
            self._status_bar.showMessage("Analysis error")

    def _vowel_display(self) -> dict | None:
        """The points-only display settings that apply now: the chosen
        method's, with annotations loaded.  Under Burg they are kept but
        ignored, so the dense Burg track shows."""
        if self._annotations is None:
            return None
        return self._vowel_displays.get(self._formant_method())

    def _start_feature_extraction(self):
        """Request feature extraction for the currently-visible region.

        Large-file optimisation is handled by the tile cache now — we
        always request the actual view bounds; the cache only enqueues
        tiles that aren't already present.
        """
        if not self._current_file_path or self._audio_data is None:
            return
        start, end = self._waveform.get_view_range()
        self._start_feature_extraction_for_view(
            max(0.0, start),
            min(self._audio_data.duration, end),
        )

    def _start_feature_extraction_for_view(
        self, start_time: float = None, end_time: float = None,
    ):
        """Ensure features are cached / extracted for ``[start, end]``.

        Computes the full extraction fingerprint, invalidates stale
        cache entries if parameters changed, enqueues missing visible
        tiles (priority 0) plus one prefetch tile on each side
        (priority 1), and renders whatever is already cached.
        """
        if not self._current_file_path or self._audio_data is None:
            return

        if start_time is None:
            start_time = 0.0
        if end_time is None:
            end_time = self._audio_data.duration
        self._current_view_range = (start_time, end_time)

        # Determine formant method
        formant_method = self._formant_method()

        # Defer a plugin method's requests until the speaker pre-pass
        # finishes, so every tile uses the same whole-file estimates.
        if formant_method != 'burg' and self._speaker_params is None:
            self._ensure_speaker_estimation()
            self._pending_feature_extraction = (start_time, end_time)
            self._status_bar.showMessage(
                "Waiting for speaker pre-pass before extracting formants..."
            )
            return

        sp = self._speaker_params or {}
        preset = self._current_formant_preset

        # Points-only display: dense base features use the cheap Burg
        # path; we overlay the method's sparse per-vowel points
        # after stitching.  The params key reflects the *base* method
        # so the tile cache isn't partitioned by display mode.
        base_method = 'burg' if self._vowel_display() else formant_method

        # The method's settings stay out of the key for Burg, which never
        # reads them — in points-only mode the base tiles *are* Burg, and
        # the overlay picks the settings up separately.
        method_settings = method_key = None
        if base_method != 'burg':
            method_settings = self._method_settings(base_method)
            method_key = get_method(base_method).key(method_settings)

        params = make_params_key(
            file_path=self._extraction_path,
            time_step=0.02,
            formant_method=base_method,
            preset=preset,
            pitch_floor=sp.get('pitch_floor'),
            pitch_ceiling=sp.get('pitch_ceiling'),
            backend=get_current_backend(),
            method_key=method_key,
        )

        # Any change of extraction parameters invalidates the old
        # cache namespace per user-specified policy.
        if self._active_params != params:
            self._feature_cache.invalidate_except(params)
            self._active_params = params
            # New params → what's on screen is definitely stale.
            self._last_applied_render = None

        duration = self._audio_data.duration
        visible_tiles = self._feature_cache.tile_indices(start_time, end_time)

        # Adjacent-tile prefetch (± 1 tile on each side of the visible
        # span).  Keeps pans hitting warm cache without unbounded fan-out.
        max_tile = (int((duration - 1e-9)
                        // self._feature_cache.tile_seconds)
                    if duration > 0 else 0)
        prefetch_tiles: list[int] = []
        if visible_tiles:
            first, last = visible_tiles[0], visible_tiles[-1]
            if first > 0:
                prefetch_tiles.append(first - 1)
            if last < max_tile:
                prefetch_tiles.append(last + 1)

        # Build extract_features kwargs — identical across tiles within
        # the same params key.
        presets_cfg = config['formant_presets']
        preset_cfg = presets_cfg.get(preset, presets_cfg['male'])
        analysis_cfg = config['analysis']
        extract_kwargs = dict(
            time_step=0.02,
            max_formant=preset_cfg['max_formant'],
            pitch_floor=(sp.get('pitch_floor')
                         if sp.get('pitch_floor') is not None
                         else analysis_cfg['default_pitch_floor']),
            pitch_ceiling=(sp.get('pitch_ceiling')
                           if sp.get('pitch_ceiling') is not None
                           else analysis_cfg['default_pitch_ceiling']),
            formant_method=base_method,
            method_settings=method_settings,
        )

        # Enqueue visible first (priority 0), then prefetches (1).
        for idx in visible_tiles:
            if (self._feature_cache.has(params, idx)
                    or self._feature_cache.is_pending(params, idx)):
                continue
            self._feature_cache.mark_pending(params, idx)
            tstart, tend = self._feature_cache.tile_range(idx, duration)
            self._feature_worker.enqueue(
                0, params, idx, self._extraction_path,
                tstart, tend, dict(extract_kwargs),
            )
        for idx in prefetch_tiles:
            if (self._feature_cache.has(params, idx)
                    or self._feature_cache.is_pending(params, idx)):
                continue
            self._feature_cache.mark_pending(params, idx)
            tstart, tend = self._feature_cache.tile_range(idx, duration)
            self._feature_worker.enqueue(
                1, params, idx, self._extraction_path,
                tstart, tend, dict(extract_kwargs),
            )

        # Apply whatever cached tiles we already have; vowel-only
        # overlay (if active) fires when tiles are complete.
        self._apply_cached_features_for_view(params, visible_tiles)

        self._update_extraction_status(
            params, visible_tiles, start_time, end_time,
        )

    def _update_extraction_status(
        self,
        params: tuple,
        visible_tiles: list[int],
        view_start: float | None = None,
        view_end: float | None = None,
    ) -> None:
        """Refresh the status-bar / Extract-button text for current state.

        Three possible states:
          * base tiles still extracting → ``Extracting N tile(s)``
          * base tiles done but vowel overlay in flight → ``Extracting
            vowel formants…``.  Without this the bar would say
            ``Features ready`` while the sparse vowel dots haven't
            arrived yet, which is misleading.
          * everything complete → ``Features ready``.
        """
        missing = [i for i in visible_tiles
                   if not self._feature_cache.has(params, i)]
        suffix = (f" ({view_start:.1f}-{view_end:.1f}s)"
                  if view_start is not None and view_end is not None
                  else "")
        if missing:
            self._extract_btn.setEnabled(False)
            self._extract_btn.setText("Extracting...")
            self._status_bar.showMessage(
                f"Extracting {len(missing)} tile(s){suffix}..."
            )
        elif (self._vowel_overlay_thread is not None
              and self._vowel_overlay_thread.isRunning()):
            self._extract_btn.setEnabled(False)
            self._extract_btn.setText("Extracting vowels...")
            self._status_bar.showMessage(
                f"Extracting vowel formants{suffix}..."
            )
        else:
            self._extract_btn.setEnabled(True)
            self._extract_btn.setText("Features Ready")
            self._status_bar.showMessage(f"Features ready{suffix}")

    def _apply_cached_features_for_view(
        self, params: tuple, visible_tiles: list[int],
    ) -> None:
        """Stitch cached tiles for the view and push to the spectrogram.

        Missing tiles are skipped silently — the caller sees partial
        features (e.g. the left half of a view) while the rest is still
        extracting.  If vowel-only overlay is active and all visible
        tiles are cached, fire the overlay thread to fill in per-vowel
        points; otherwise defer (partial overlays would look worse than
        none).

        Fast-path: rebuilding the 8 overlay scatter plots costs
        ~50–100 ms on the main thread.  When a pan stops within the
        same tile set (e.g. ±1 s within a 10 s tile), the cached-tile
        fingerprint hasn't changed and we can skip the rebuild
        entirely — that's what keeps continuous panning smooth.

        The fingerprint includes ``_vowel_display()`` so that changing
        vowel-mode settings (tier / pattern / points) forces
        a re-render + overlay re-fire even when the base tile set
        hasn't changed.
        """
        cached_tiles = tuple(
            i for i in visible_tiles if self._feature_cache.has(params, i)
        )
        vd = self._vowel_display()
        # The method's settings ride along here rather than in ``params``:
        # points-only mode extracts its base tiles with Burg, so the params
        # key can't carry them, but the sparse overlay does change with
        # them and has to be re-fired.
        method_id = self._formant_method()
        vd_key = (
            tuple(sorted(vd.items()))
            + ((method_id, get_method(method_id).key(self._method_settings(method_id))),)
            if vd else None
        )
        fingerprint = (params, cached_tiles, vd_key)
        if fingerprint == self._last_applied_render:
            return  # identical stitched features already on screen

        features = self._feature_cache.stitch(params, visible_tiles)
        if features is None:
            return

        # Vowel-only mode: the tile worker produces dense Burg formants
        # (they're the cheap base for pitch/intensity/CoG/... which we
        # *do* want).  Without this blanking, the user sees a flash of
        # dense red/pink formant dots in between the tile landing and
        # the much slower vowel-extraction subprocess finishing.  The
        # overlay thread will fill in the sparse per-vowel points on
        # return; until then, the formant overlay stays empty.
        if vd and len(features.times) > 0:
            _n = len(features.times)
            features.formants = {
                k: np.full(_n, np.nan) for k in ('F1', 'F2', 'F3', 'F4')
            }
            features.bandwidths = {
                k: np.full(_n, np.nan) for k in ('B1', 'B2', 'B3', 'B4')
            }

        self._last_applied_render = fingerprint
        self._features = features
        self._spectrogram.set_features(features)
        self._update_overlay_availability(features)

        # Vowel-only overlay: only fire once the visible region is
        # fully tiled — partial overlays confuse users and the
        # extraction isn't incremental anyway.
        all_cached = all(self._feature_cache.has(params, i)
                         for i in visible_tiles)
        if (all_cached
                and vd
                and params == self._active_params):
            self._launch_vowel_overlay(features)

    def _launch_vowel_overlay(self, features: AcousticFeatures) -> None:
        """Run the expensive vowel-only overlay off the UI thread."""
        vd = self._vowel_display()
        tier_name = vd.get('tier') if vd else None
        tier = next((t for t in self._annotations.get_tiers()
                     if t.name == tier_name), None)
        if tier is None:
            return
        # Mark vowel rows as pending: Ctrl+C during the in-flight
        # window shouldn't return rows from a previous view.
        self._spectrogram.set_vowel_rows(None, None)
        intervals = [
            (iv.start, iv.end, iv.text)
            for iv in tier.get_intervals()
            if iv.text and iv.text.strip()
        ]
        vstart, vend = self._current_view_range or (
            float(features.times[0]) if len(features.times) else 0.0,
            float(features.times[-1]) if len(features.times) else 0.0,
        )
        # Cancel any previous overlay in-flight; a new view trumps it.
        if (self._vowel_overlay_thread is not None
                and self._vowel_overlay_thread.isRunning()):
            # We don't interrupt — just disconnect so we don't receive
            # its finished signal.  It'll complete harmlessly.
            try:
                self._vowel_overlay_thread.finished.disconnect()
                self._vowel_overlay_thread.error.disconnect()
            except (TypeError, RuntimeError):
                pass

        self._vowel_overlay_thread = _VowelOverlayThread(
            features, self._extraction_path, self._formant_method(), vd,
            intervals, vstart, vend,
            self._method_settings(self._formant_method()),
        )
        self._vowel_overlay_thread.finished.connect(
            self._on_vowel_overlay_ready
        )
        self._vowel_overlay_thread.error.connect(
            self._on_vowel_overlay_error
        )
        self._vowel_overlay_thread.start()

    def _on_vowel_overlay_ready(
        self, features: AcousticFeatures, rows: list,
    ) -> None:
        # Only apply if this is still the active features object
        # (prevents a late thread from clobbering a newer render).
        if features is self._features:
            self._spectrogram.set_features(features)
            self._update_overlay_availability(features)
            # Stash the extraction rows so Ctrl+C can copy them with
            # label / point / formants / tier columns.
            self._spectrogram.set_vowel_rows(
                rows, self._vowel_display(),
            )
            # Bump the status bar out of "Extracting vowel formants..."
            # now that the sparse points have landed.
            if (self._active_params is not None
                    and self._current_view_range is not None):
                vs, ve = self._current_view_range
                visible_tiles = self._feature_cache.tile_indices(vs, ve)
                self._update_extraction_status(
                    self._active_params, visible_tiles, vs, ve,
                )

    def _on_vowel_overlay_error(self, msg: str) -> None:
        self._status_bar.showMessage("Vowel overlay failed", 5000)
        print(f"Vowel overlay error: {msg}")

    def _on_tile_ready(
        self, params: tuple, idx: int,
        features: AcousticFeatures,
    ) -> None:
        """Worker-thread callback: a tile finished extracting."""
        self._feature_cache.put(params, idx, features)
        # Ignore stale results (user has since switched params).  We
        # still cached them in case they flip back, but nothing to
        # render now.
        if params != self._active_params:
            return
        if self._current_view_range is None:
            return
        vstart, vend = self._current_view_range
        visible_tiles = self._feature_cache.tile_indices(vstart, vend)
        if idx not in visible_tiles:
            # Prefetch landed — silently cached for later.
            return
        self._apply_cached_features_for_view(params, visible_tiles)
        self._update_extraction_status(
            params, visible_tiles, vstart, vend,
        )

    def _on_tile_error(
        self, params: tuple, idx: int, msg: str,
    ) -> None:
        """Worker-thread callback: a tile extraction failed."""
        self._feature_cache.unmark_pending(params, idx)
        print(f"Tile extraction error (idx={idx}):\n{msg}")
        if params != self._active_params:
            return  # a stale request; nothing on screen depends on it
        # The view's features won't come: say why, and keep it up (a
        # 5 s flash left the old method's formants looking current).
        lines = [ln for ln in msg.strip().splitlines() if ln.strip()]
        # The exception line itself (first line of the message), shortened.
        reason = (lines[0] if lines else 'unknown error')[:200]
        self._extract_btn.setEnabled(True)
        self._extract_btn.setText("Extract Features")
        self._status_bar.showMessage(f"Feature extraction failed: {reason}")

    def _toggle_playback(self):
        """Toggle play/pause."""
        if self._audio_data is None:
            return

        if self._player.is_playing:
            self._player.pause()
            self._playback_timer.stop()
            self._play_btn.setText("▶ Play")
        else:
            # Check for selection first
            selection = self._waveform.get_selection()
            if selection:
                # Play selection
                self._player.play(selection[0], selection[1])
            else:
                # No selection - play from cursor to end of visible region
                cursor_time = self._waveform._cursor_time
                view_start, view_end = self._waveform.get_view_range()
                # Clamp to valid range
                start_time = max(0, min(cursor_time, self._audio_data.duration))
                end_time = min(view_end, self._audio_data.duration)
                if start_time < end_time:
                    self._player.play(start_time, end_time)
                else:
                    # Cursor at end, play from beginning of view
                    self._player.play(max(0, view_start), end_time)
            self._playback_timer.start()
            self._play_btn.setText("❚❚ Pause")

    def _stop_playback(self):
        """Stop playback."""
        self._player.stop()
        self._playback_timer.stop()
        self._play_btn.setText("▶ Play")

    def _play_selection(self):
        """Play the current selection."""
        selection = self._waveform.get_selection()
        if selection and self._audio_data:
            self._player.play(selection[0], selection[1])
            self._playback_timer.start()
            self._play_btn.setText("❚❚ Pause")

    def _play_interval(self, start: float, end: float):
        """Play a specific interval (from annotation)."""
        if self._audio_data:
            self._player.play(start, end)
            self._playback_timer.start()
            self._play_btn.setText("❚❚ Pause")

    def _update_playback_cursor(self):
        """Update cursor position during playback."""
        if self._player.is_playing:
            time = self._player.current_time
            self._waveform.set_cursor_position(time)
            self._spectrogram.set_cursor_position(time)
            self._annotation_editor.set_cursor_position(time)
            self._time_label.setText(f"Time: {time:.3f}s")

    def _on_playback_finished(self):
        """Handle playback finished."""
        self._playback_timer.stop()
        self._play_btn.setText("▶ Play")

    def _zoom_in(self):
        """Zoom in on time axis."""
        if self._audio_data is None:
            return
        start, end = self._waveform.get_view_range()
        min_view = config['analysis']['min_view_duration']
        if end - start <= min_view:
            return
        center = (start + end) / 2
        width = max((end - start) / 2, min_view)
        self._waveform.setXRange(center - width / 2, center + width / 2)

    def _zoom_out(self):
        """Zoom out on time axis."""
        if self._audio_data is None:
            return
        start, end = self._waveform.get_view_range()
        center = (start + end) / 2
        width = (end - start) * 2  # Double the width
        new_start = max(0, center - width / 2)
        new_end = min(self._audio_data.duration, center + width / 2)
        self._waveform.setXRange(new_start, new_end)

    def _on_amp_changed(self, slider_value: int):
        """Handle playback amplification slider change."""
        gain = slider_value / 100.0
        self._player.gain = gain
        self._amp_label.setText(f"{gain:.1f}x")
        self._amp_slider.setToolTip(f"Playback amplification ({gain:.1f}x)")

    def _fit_view(self):
        """Fit entire audio to view."""
        if self._audio_data is None:
            return
        self._waveform.setXRange(0, self._audio_data.duration)

    def _pan_left(self):
        """Pan view to the left."""
        if self._audio_data is None:
            return
        start, end = self._waveform.get_view_range()
        width = end - start
        pan_amount = width * 0.25  # Pan by 25% of visible width
        new_start = max(0, start - pan_amount)
        new_end = new_start + width
        self._waveform.setXRange(new_start, new_end)

    def _pan_right(self):
        """Pan view to the right."""
        if self._audio_data is None:
            return
        start, end = self._waveform.get_view_range()
        width = end - start
        pan_amount = width * 0.25  # Pan by 25% of visible width
        new_end = min(self._audio_data.duration, end + pan_amount)
        new_start = new_end - width
        new_start = max(0, new_start)
        self._waveform.setXRange(new_start, new_end)

    def _zoom_to_selection(self):
        """Zoom to fit the current selection."""
        selection = self._waveform.get_selection()
        if selection is None:
            self._status_bar.showMessage("No selection to zoom to")
            return
        start, end = selection
        # Add small padding (5%)
        padding = (end - start) * 0.05
        self._waveform.setXRange(start - padding, end + padding)

    def _import_textgrid(self):
        """Import annotations from a TextGrid file (via dialog)."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open TextGrid or .mzd Document",
            "",
            "Annotations (*.TextGrid *.textgrid *.mzd *.mzd.gz);;TextGrid Files (*.TextGrid *.textgrid);;"
            "Annotation Documents (*.mzd *.mzd.gz);;All Files (*)"
        )
        if file_path:
            self._import_textgrid_file(file_path)

    def _import_textgrid_file(self, file_path: str):
        """Import annotations from a TextGrid file path (or a .mzd document's)."""
        if is_mzd(file_path):
            self._open_document(file_path)
            return
        try:
            annotations = read_textgrid(file_path)
            self._close_doc()
            self._annotations = annotations
            if self._audio_data:
                self._annotations.duration = self._audio_data.duration
            self._annotation_editor.set_annotations(self._annotations)
            self._clear_redo()  # the tiers changed outside undo: nothing to redo
            self._refresh_spectrogram_annotations()
            self._textgrid_path = file_path
            self._is_dirty = False
            self._update_window_title()
            self._autosave_timer.start()
            self._status_bar.showMessage(
                f"Opened {self._annotations.num_tiers} tier(s) from {Path(file_path).name}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Open Error", f"Failed to open TextGrid: {e}")

    # ── .mzd documents (ozen/mzd) ────────────────────────────────────────

    def _open_document(self, file_path: str) -> bool:
        """Open a .mzd document (plain or gzipped YAML / JSON): its tiers replace the annotations."""
        try:
            doc, gz = read_document(file_path)
        except Exception as e:
            QMessageBox.critical(self, "Open Error", f"Failed to open the .mzd document: {e}")
            return False
        self._annotation_editor.clear_undo()
        self._clear_redo()
        self._doc.open(doc, file_path, gz)
        self._show_doc()
        self._textgrid_path = file_path
        self._is_dirty = False
        self._update_window_title()
        self._autosave_timer.start()
        self._doc_mode_changed()
        self._status_bar.showMessage(
            f"Opened {self._annotations.num_tiers} tier(s) from the document {Path(file_path).name}")
        return True

    def _close_doc(self) -> None:
        """Leave document mode (a TextGrid, new tiers or a new recording replace the tiers)."""
        if not self._doc.active():
            return
        self._doc.close()
        self._annotation_editor.clear_undo()
        self._clear_redo()
        self._doc_mode_changed()

    def _doc_mode_changed(self) -> None:
        on = self._doc.active()
        self._doc_menu.setEnabled(on)
        self._export_doc_tg_action.setEnabled(on)
        # A document's structure links its edges, whatever the toggle
        self._link_boundaries_action.setEnabled(not on)
        self._link_boundaries_action.setToolTip(
            "In a .mzd document a word's edges and its phones' (and an utterance's and its "
            "words') always move together" if on else
            "Dragging a boundary also moves the boundaries of the other tiers "
            "at the same time (e.g. a word's end and its last phone's end)")

    def _show_doc(self) -> None:
        """Draw the tiers from the open document (after an edit, a refusal, an undo)."""
        if not self._doc.active():
            return
        duration = self._audio_data.duration if self._audio_data is not None else 0.0
        active = self._annotations.active_tier_index if self._annotations is not None else 0
        self._annotations = self._doc.annotations(duration)
        self._annotations.active_tier_index = active
        self._annotation_editor.set_annotations(self._annotations)
        self._refresh_spectrogram_annotations()

    def _doc_message(self, text: str) -> None:
        """Why a document edit was refused (or '' when one went through)."""
        if text:
            self._status_bar.showMessage(text, 12000)

    _DOC_WHO_KEY = "mzd/who"

    def _doc_who(self, ask: bool = False) -> str:
        """The name a document's edits are logged under: asked once, remembered."""
        try:
            who = str(self._settings().value(self._DOC_WHO_KEY, "") or "")
        except Exception:
            who = ""
        if who.strip() and not ask:
            return who.strip()
        name, ok = QInputDialog.getText(
            self, "Editor Name",
            "Your name, for the document's log of who edited it:", text=who)
        if ok and name.strip():
            who = name.strip()
            try:
                self._settings().setValue(self._DOC_WHO_KEY, who)
            except Exception:
                pass
        return who.strip()

    def _doc_selection(self) -> tuple[float, float] | None:
        sel = self._waveform.get_selection()
        if sel is None or sel[1] - sel[0] <= 0:
            self._status_bar.showMessage("Select the stretch of time first (drag on the waveform).", 6000)
            return None
        return sel

    def _doc_ratify(self) -> None:
        sel = self._annotation_editor.get_selected_interval()
        if sel is None:
            self._status_bar.showMessage(
                "Select an utterance, word or phone (click it) to ratify its times.", 6000)
            return
        tier_idx, idx, _ = sel
        self._annotation_editor._hide_text_editor()
        if self._doc.ratify(tier_idx, idx):
            self._status_bar.showMessage("Ratified.", 3000)

    def _doc_pick(self, title: str, items: list[str]) -> int | None:
        if not items:
            return None
        choice, ok = QInputDialog.getItem(self, title, title + ":", items, 0, False)
        return items.index(choice) if ok else None

    def _doc_restore(self) -> None:
        if not self._doc.active():
            return
        deleted = self._doc.view.deleted
        if not deleted:
            self._status_bar.showMessage("The document has no deleted phones.", 4000)
            return
        sel = self._doc_selection()
        if sel is None:
            return
        i = self._doc_pick("Restore at the selection",
                          [f"/{d.phone}/ in {d.word} (deleted by {d.cause})" for d in deleted])
        if i is not None:
            self._doc.restore(deleted[i].path, *sel)

    def _doc_place(self) -> None:
        if not self._doc.active():
            return
        untimed = self._doc.view.untimed
        if not untimed:
            self._status_bar.showMessage("The document has no untimed words or phones.", 4000)
            return
        sel = self._doc_selection()
        if sel is None:
            return

        def describe(it):
            out = it['label']
            if 'start' in it:
                out += f" from {it['start']}"
            if 'end' in it:
                out += f" to {it['end']}"
            return out + (" (word)" if 'p' not in it['path'] else " (phone)")
        i = self._doc_pick("Place at the selection", [describe(it) for it in untimed])
        if i is not None:
            self._doc.place(untimed[i]['path'], *sel)

    def _doc_show_log(self) -> None:
        if not self._doc.active():
            return
        log = self._doc.doc.get('edits') or []
        text = "\n".join(f"{e['who']} ({e['tool']}, {e['at']}): {e['changes']} change"
                         f"{'' if e['changes'] == 1 else 's'}" for e in log) or "No edits logged yet."
        QMessageBox.information(self, "Edit Log", text)

    def _export_doc_textgrid(self) -> None:
        if not self._doc.active():
            return
        base = self._doc.path or self._current_file_path or "annotations"
        default = re.sub(r'(\.mzd)?(\.gz)?$', '', str(base), flags=re.IGNORECASE)
        default = str(Path(default).with_suffix('.TextGrid'))
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Document as TextGrid", default, "TextGrid Files (*.TextGrid);;All Files (*)")
        if not file_path:
            return
        try:
            Path(file_path).write_text(self._doc.textgrid(), encoding='utf-8')
            self._status_bar.showMessage(f"Exported the document as {Path(file_path).name}", 4000)
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to write the TextGrid: {e}")

    def _refuse_in_doc(self, what: str) -> bool:
        """True (with a message) when ``what`` can't be done to an open document."""
        if not self._doc.active():
            return False
        QMessageBox.information(
            self, "Document", f"{what}: a .mzd document's tiers come from its utterances, words "
            "and phones. Export it as a TextGrid to work on plain tiers.")
        return True

    def _load_config_dialog(self):
        """Load a config file via dialog."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Config",
            "",
            "Config Files (*.yaml *.yml *.json);;All Files (*)"
        )
        if file_path:
            try:
                reload_config(file_path)
                self._status_bar.showMessage(f"Loaded config from {Path(file_path).name}")
                QMessageBox.information(
                    self,
                    "Config Loaded",
                    f"Configuration loaded from:\n{file_path}\n\n"
                    "Note: Some settings (like colors) will take effect "
                    "when you reload the audio file or restart the application."
                )
            except Exception as e:
                QMessageBox.critical(self, "Config Error", f"Failed to load config: {e}")

    def _create_predefined_tiers(self, tier_names: list[str]):
        """Create annotation tiers with predefined names."""
        if self._audio_data is None:
            return

        self._close_doc()
        self._annotations = AnnotationSet(duration=self._audio_data.duration)
        for name in tier_names:
            self._annotations.add_tier(name)
        self._annotation_editor.set_annotations(self._annotations)
        self._clear_redo()  # the tiers changed outside undo: nothing to redo
        self._refresh_spectrogram_annotations()
        # Don't mark as dirty - empty tiers are not unsaved work
        self._update_window_title()
        self._autosave_timer.start()
        self._status_bar.showMessage(
            f"Created {len(tier_names)} tier(s): {', '.join(tier_names)}"
        )

    def set_default_tier_names(self, tier_names: list[str]):
        """Set the default tier names to use when opening new files.

        Args:
            tier_names: List of tier names. If empty, falls back to ["Annotation"].
        """
        self._default_tier_names = tier_names

    def _setup_textgrid_path(self, file_path: str):
        """Setup a TextGrid path for saving (may be new or existing file)."""
        self._textgrid_path = file_path
        # Don't mark as dirty - just setting up a path is not unsaved work
        self._update_window_title()
        self._autosave_timer.start()

    def setup_textgrid_from_path(self, file_path: str, tier_names: list[str] | None = None) -> bool:
        """Setup TextGrid from a path - load existing or create new with confirmation.

        Args:
            file_path: Path to TextGrid file (may or may not exist)
            tier_names: Tier names to create if file doesn't exist

        Returns:
            True if setup succeeded, False if user cancelled
        """
        path = Path(file_path)

        if path.exists():
            # Load existing file
            self._import_textgrid_file(file_path)
            return True
        elif is_mzd(file_path):
            QMessageBox.warning(self, "Open Document", f"The .mzd document does not exist:\n{file_path}")
            return False
        else:
            # File doesn't exist - ask user if they want to create it
            tier_info = ""
            if tier_names:
                tier_info = f"\n\nTiers to create: {', '.join(tier_names)}"

            reply = QMessageBox.question(
                self,
                "Create New TextGrid",
                f"TextGrid file does not exist:\n{file_path}\n\n"
                f"Do you want to create it?{tier_info}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.Yes:
                # Create tiers (or default tier)
                if tier_names:
                    self._create_predefined_tiers(tier_names)
                # Set the path for saving
                self._textgrid_path = file_path
                self._update_window_title()
                self._status_bar.showMessage(
                    f"New TextGrid will be saved to {path.name}"
                )
                return True
            else:
                return False

    def _save_textgrid(self):
        """Save annotations to the current TextGrid path, or prompt for path.

        When the audio has pending cut/paste edits, asks first whether to
        overwrite the audio file, save it elsewhere, or leave it unsaved —
        overwriting a recording is not something a reflexive Ctrl+S
        should do silently.  Cancel saves nothing at all.

        Returns the audio choice (``None`` when the audio wasn't dirty) so
        the close path can tell "don't save audio" from a failed save.
        """
        audio_choice = None
        if self._is_audio_dirty:
            audio_choice = self._ask_audio_save()
            if audio_choice == 'cancel':
                return audio_choice

        if self._annotations is None or self._annotations.num_tiers == 0:
            if not self._is_audio_dirty:
                QMessageBox.warning(self, "Save", "No annotations to save.")
                return audio_choice
        else:
            if self._textgrid_path:
                self._do_save_textgrid(self._textgrid_path)
            else:
                self._save_textgrid_as()

        if audio_choice == 'overwrite':
            self._save_audio_to_current_path()
        elif audio_choice == 'save_as':
            self._save_audio_as()
        return audio_choice

    def _ask_audio_save(self) -> str:
        """'overwrite' | 'save_as' | 'skip' | 'cancel' for pending audio edits."""
        name = Path(self._current_file_path).name if self._current_file_path else "the audio file"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Save Audio")
        box.setText(f"The audio has unsaved edits (cut / paste).\n\n"
                    f"Overwrite {name}?")
        box.setInformativeText(
            "Annotations are saved either way (unless you cancel).")
        overwrite = box.addButton("Overwrite", QMessageBox.ButtonRole.DestructiveRole)
        save_as = box.addButton("Save Audio As…", QMessageBox.ButtonRole.AcceptRole)
        skip = box.addButton("Don't Save Audio", QMessageBox.ButtonRole.NoRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save_as)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is overwrite:
            return 'overwrite'
        if clicked is save_as:
            return 'save_as'
        if clicked is skip:
            return 'skip'
        return 'cancel'

    def _save_audio_to_current_path(self) -> None:
        """Write the in-memory audio buffer back to ``_current_file_path``.

        Overwrites unconditionally — callers ask first (see
        ``_ask_audio_save``).  Failure shows a critical dialog and leaves
        the dirty flag set.
        """
        if self._audio_data is None or not self._current_file_path:
            return
        try:
            import soundfile as sf
            sf.write(
                self._current_file_path,
                self._audio_data.samples,
                self._audio_data.sample_rate,
            )
            self._is_audio_dirty = False
            self._update_window_title()
            self._status_bar.showMessage(
                f"Saved audio to {Path(self._current_file_path).name}", 4000,
            )
        except Exception as e:
            QMessageBox.critical(
                self, "Save Audio Error",
                f"Failed to save audio: {e}",
            )

    def _save_audio_as(self) -> None:
        """Prompt for a new path and save the in-memory audio there.

        Updates ``_current_file_path`` to the new location so the
        next plain Ctrl+S round-trips to the same file.
        """
        if self._audio_data is None:
            QMessageBox.warning(self, "Save Audio", "No audio loaded.")
            return
        default_name = ""
        if self._current_file_path:
            default_name = self._current_file_path
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Audio As", default_name,
            "WAV Files (*.wav);;FLAC Files (*.flac);;All Files (*)",
        )
        if not file_path:
            return
        try:
            import soundfile as sf
            sf.write(file_path, self._audio_data.samples,
                     self._audio_data.sample_rate)
        except Exception as e:
            QMessageBox.critical(
                self, "Save Audio Error",
                f"Failed to save audio: {e}",
            )
            return
        self._current_file_path = file_path
        self._is_audio_dirty = False
        self._update_window_title()
        self._status_bar.showMessage(
            f"Saved audio to {Path(file_path).name}", 4000,
        )

    def _save_textgrid_as(self):
        """Save annotations to a new TextGrid file (always prompts); an open .mzd document as a document."""
        if self._doc.active():
            default = mzd_path(self._textgrid_path or (
                Path(self._current_file_path).stem + ".mzd" if self._current_file_path else "annotations.mzd"))
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Document As", default, "Annotation Documents (*.mzd);;All Files (*)")
            if file_path:
                self._do_save_textgrid(file_path)
                if not self._is_dirty:
                    self._textgrid_path = file_path
                    self._doc.path = file_path
                    self._update_window_title()
            return
        if self._annotations is None or self._annotations.num_tiers == 0:
            QMessageBox.warning(self, "Save", "No annotations to save.")
            return

        # Default filename based on audio file or existing textgrid path
        default_name = ""
        if self._textgrid_path:
            default_name = self._textgrid_path
        elif self._current_file_path:
            default_name = Path(self._current_file_path).stem + ".TextGrid"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save TextGrid As",
            default_name,
            "TextGrid Files (*.TextGrid);;All Files (*)"
        )
        if file_path:
            self._do_save_textgrid(file_path)
            self._textgrid_path = file_path
            self._update_window_title()

    def _do_save_textgrid(self, file_path: str):
        """Actually save the TextGrid (or the open .mzd document) to the given path."""
        if self._doc.active():
            try:
                self._doc.save(file_path)
                self._is_dirty = False
                self._update_window_title()
                self._status_bar.showMessage(f"Saved the document to {Path(file_path).name}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Failed to save the .mzd document: {e}")
            return
        try:
            write_textgrid(self._annotations, file_path)
            self._is_dirty = False
            self._update_window_title()
            self._status_bar.showMessage(f"Saved annotations to {Path(file_path).name}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save TextGrid: {e}")

    def _import_tsv(self):
        """Import annotations from a TSV file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import TSV",
            "",
            "TSV Files (*.tsv *.txt);;All Files (*)"
        )
        if file_path:
            try:
                annotations = read_tsv(file_path)
                self._close_doc()
                self._annotations = annotations
                if self._audio_data:
                    self._annotations.duration = self._audio_data.duration
                self._annotation_editor.set_annotations(self._annotations)
                self._clear_redo()  # the tiers changed outside undo: nothing to redo
                self._status_bar.showMessage(
                    f"Imported {self._annotations.num_tiers} tier(s) from {Path(file_path).name}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Import Error", f"Failed to import TSV: {e}")

    def _export_tsv(self):
        """Export annotations to a TSV file."""
        if self._annotations is None or self._annotations.num_tiers == 0:
            QMessageBox.warning(self, "Export", "No annotations to export.")
            return

        default_name = ""
        if self._current_file_path:
            default_name = Path(self._current_file_path).stem + ".tsv"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export TSV",
            default_name,
            "TSV Files (*.tsv);;All Files (*)"
        )
        if file_path:
            try:
                write_tsv(self._annotations, file_path)
                self._status_bar.showMessage(f"Exported annotations to {Path(file_path).name}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export TSV: {e}")

    def _get_annotation_intervals_at_time(self, time: float) -> dict[str, str]:
        """Get annotation intervals at a specific time.

        This is called by the spectrogram to populate data points with
        annotation context.

        Args:
            time: Time position in seconds

        Returns:
            Dict mapping tier name to interval text at that time
        """
        intervals = {}
        if self._annotations is None:
            return intervals

        for tier in self._annotations.get_tiers():
            try:
                _, interval = tier.get_interval_at_time(time)
                intervals[tier.name] = interval.text
            except (ValueError, IndexError):
                intervals[tier.name] = ""

        return intervals

    def _refresh_spectrogram_annotations(self) -> None:
        """Push the current annotation tier list into the spectrogram
        so Ctrl+C / export can include tier-label columns."""
        tier_names = (
            [t.name for t in self._annotations.get_tiers()]
            if self._annotations is not None else []
        )
        self._spectrogram.set_annotation_provider(
            self._get_annotation_intervals_at_time, tier_names,
        )

    def _import_points_tsv(self):
        """Import data collection points from a TSV file."""
        # Use last directory or current file's directory
        start_dir = self._last_points_dir
        if not start_dir and self._current_file_path:
            start_dir = str(Path(self._current_file_path).parent)

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Point Information",
            start_dir or "",
            "TSV Files (*.tsv);;All Files (*)"
        )
        if file_path:
            try:
                self._last_points_dir = str(Path(file_path).parent)
                data_points = self._spectrogram.get_data_points()
                count = data_points.import_tsv(file_path)

                # Create visual items for imported points
                for point in data_points.points:
                    if point.id not in self._spectrogram._data_point_items:
                        self._spectrogram._create_data_point_item(point)

                self._status_bar.showMessage(
                    f"Imported {count} point(s) from {Path(file_path).name}"
                )
                self._mark_dirty()
            except Exception as e:
                QMessageBox.critical(self, "Import Error", f"Failed to import points: {e}")

    def _export_points_tsv(self):
        """Export data collection points to a TSV file."""
        data_points = self._spectrogram.get_data_points()
        if not data_points.points:
            QMessageBox.warning(self, "Export", "No data points to export.")
            return

        # Use last directory or current file's directory
        start_dir = self._last_points_dir
        if not start_dir and self._current_file_path:
            start_dir = str(Path(self._current_file_path).parent)

        default_name = ""
        if self._current_file_path:
            default_name = Path(self._current_file_path).stem + "_points.tsv"
            if start_dir:
                default_name = str(Path(start_dir) / default_name)

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Point Information",
            default_name,
            "TSV Files (*.tsv);;All Files (*)"
        )
        if file_path:
            try:
                self._last_points_dir = str(Path(file_path).parent)

                # Get tier names for column ordering
                tier_names = None
                if self._annotations:
                    tier_names = [tier.name for tier in self._annotations.get_tiers()]

                # Export with annotation provider for current annotations
                data_points.export_tsv(
                    file_path,
                    tier_names,
                    annotation_provider=self._get_annotation_intervals_at_time
                )
                self._status_bar.showMessage(
                    f"Exported {len(data_points.points)} point(s) to {Path(file_path).name}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export points: {e}")

    def _export_figure(self):
        """Export the current view as a publication-quality figure."""
        if self._current_file_path is None:
            QMessageBox.warning(self, "Export Figure", "Load an audio file first.")
            return

        # Gather current state
        view_start, view_end = self._spectrogram.get_view_range()
        duration = self._audio_data.duration if self._audio_data else 1.0

        # The offline renderer draws the praatfan overlays only.
        shown = self._overlay_bar.visible()
        current_overlays = {key: shown.get(key, False)
                            for key, _ in ExportFigureDialog.OVERLAY_NAMES}

        # Default output path based on audio file
        default_path = str(Path(self._current_file_path).with_suffix('.png'))

        dialog = ExportFigureDialog(
            parent=self,
            current_overlays=current_overlays,
            view_start=view_start,
            view_end=view_end,
            duration=duration,
            default_path=default_path,
        )

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        settings = dialog.get_settings()

        # Determine time range
        start = settings['start'] if settings['start'] is not None else view_start
        end = settings['end'] if settings['end'] is not None else view_end

        # Gather current spectrogram settings
        bandwidth_text = self._bandwidth_combo.currentText()
        bandwidth = 'wideband' if bandwidth_text == 'Wideband' else 'narrowband'

        colormap_text = self._colormap_combo.currentText()
        colormap_map = {'grayscale': 'Greys', 'inferno': 'inferno', 'viridis': 'viridis'}
        colormap = colormap_map.get(colormap_text, 'Greys')

        max_freq = self._get_max_frequency()
        dynamic_range = float(config['spectrogram']['dynamic_range'])
        pitch_floor = float(config['pitch']['display_floor'])
        pitch_ceiling = float(config['pitch']['display_ceiling'])

        # Export data points to a temp file if any exist
        point_sets = None
        data_points = self._spectrogram.get_data_points()
        if data_points.points:
            tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False, encoding='utf-8')
            tmp.write('time\tfrequency\n')
            for pt in sorted(data_points.points, key=lambda p: p.time):
                tmp.write(f'{pt.time}\t{pt.frequency}\n')
            tmp.close()
            point_sets = [('orange', tmp.name)]

        # Determine TextGrid path (use current if loaded)
        textgrid_path = self._textgrid_path if (self._annotations and self._annotations.num_tiers > 0
                                                and not self._doc.active()) else None

        # If annotations exist but no saved TextGrid, write to temp file
        tmp_textgrid_path = None
        if textgrid_path is None and self._annotations and self._annotations.num_tiers > 0:
            tmp_tg = tempfile.NamedTemporaryFile(mode='w', suffix='.TextGrid', delete=False, encoding='utf-8')
            tmp_tg.close()
            write_textgrid(self._annotations, tmp_tg.name)
            textgrid_path = tmp_tg.name
            tmp_textgrid_path = tmp_tg.name

        try:
            from ..render import render_spectrogram

            self._status_bar.showMessage("Exporting figure...")

            render_spectrogram(
                audio_path=self._extraction_path,
                output_path=settings['output_path'],
                start=start,
                end=end,
                overlays=settings['overlays'],
                preset=self._current_formant_preset,
                textgrid_path=textgrid_path,
                point_sets=point_sets,
                max_freq=max_freq,
                dynamic_range=dynamic_range,
                bandwidth=bandwidth,
                colormap=colormap,
                pitch_floor=pitch_floor,
                pitch_ceiling=pitch_ceiling,
                width=settings['width'],
                height=settings['height'],
                dpi=settings['dpi'],
                legend=settings['legend'],
            )

            self._status_bar.showMessage(f"Exported figure to {Path(settings['output_path']).name}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export figure:\n{e}")
        finally:
            # Clean up temp files
            for tmp_path in [point_sets[0][1] if point_sets else None, tmp_textgrid_path]:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    def _print_figure(self):
        """Render current view to a temp PDF and open it for printing."""
        if self._current_file_path is None:
            QMessageBox.warning(self, "Print", "Load an audio file first.")
            return

        # Gather current state (same as _export_figure but no dialog)
        view_start, view_end = self._spectrogram.get_view_range()

        renderable = {key for key, _ in ExportFigureDialog.OVERLAY_NAMES}
        overlays = [key for key in self._overlay_bar.visible_keys()
                    if key in renderable]

        bandwidth_text = self._bandwidth_combo.currentText()
        bandwidth = 'wideband' if bandwidth_text == 'Wideband' else 'narrowband'

        colormap_text = self._colormap_combo.currentText()
        colormap_map = {'grayscale': 'Greys', 'inferno': 'inferno', 'viridis': 'viridis'}
        colormap = colormap_map.get(colormap_text, 'Greys')

        max_freq = self._get_max_frequency()
        dynamic_range = float(config['spectrogram']['dynamic_range'])
        pitch_floor = float(config['pitch']['display_floor'])
        pitch_ceiling = float(config['pitch']['display_ceiling'])

        # Data points to temp file
        point_sets = None
        data_points = self._spectrogram.get_data_points()
        if data_points.points:
            tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False, encoding='utf-8')
            tmp.write('time\tfrequency\n')
            for pt in sorted(data_points.points, key=lambda p: p.time):
                tmp.write(f'{pt.time}\t{pt.frequency}\n')
            tmp.close()
            point_sets = [('orange', tmp.name)]

        # TextGrid
        textgrid_path = self._textgrid_path if (self._annotations and self._annotations.num_tiers > 0
                                                and not self._doc.active()) else None
        tmp_textgrid_path = None
        if textgrid_path is None and self._annotations and self._annotations.num_tiers > 0:
            tmp_tg = tempfile.NamedTemporaryFile(mode='w', suffix='.TextGrid', delete=False, encoding='utf-8')
            tmp_tg.close()
            write_textgrid(self._annotations, tmp_tg.name)
            textgrid_path = tmp_tg.name
            tmp_textgrid_path = tmp_tg.name

        # Render to temp PDF
        stem = Path(self._current_file_path).stem
        pdf_path = os.path.join(tempfile.gettempdir(), f'ozen_{stem}.pdf')

        try:
            from ..render import render_spectrogram

            self._status_bar.showMessage("Rendering PDF for printing...")

            render_spectrogram(
                audio_path=self._extraction_path,
                output_path=pdf_path,
                start=view_start,
                end=view_end,
                overlays=overlays,
                preset=self._current_formant_preset,
                textgrid_path=textgrid_path,
                point_sets=point_sets,
                max_freq=max_freq,
                dynamic_range=dynamic_range,
                bandwidth=bandwidth,
                colormap=colormap,
                pitch_floor=pitch_floor,
                pitch_ceiling=pitch_ceiling,
                legend=bool(overlays),
            )

            # Open PDF in system viewer
            from PyQt6.QtGui import QDesktopServices
            from PyQt6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(pdf_path))
            self._status_bar.showMessage(f"Opened {Path(pdf_path).name} for printing")

        except Exception as e:
            QMessageBox.critical(self, "Print Error", f"Failed to render PDF:\n{e}")
        finally:
            # Clean up temp data files (not the PDF — the viewer needs it)
            for tmp_path in [point_sets[0][1] if point_sets else None, tmp_textgrid_path]:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    def _add_tier(self):
        """Add a new annotation tier."""
        if self._refuse_in_doc("Tiers can't be added"):
            return
        if self._annotations is None:
            if self._audio_data is None:
                QMessageBox.warning(self, "Add Tier", "Load an audio file first.")
                return
            self._annotations = AnnotationSet(duration=self._audio_data.duration)

        if self._annotations.num_tiers >= AnnotationSet.MAX_TIERS:
            QMessageBox.warning(
                self, "Add Tier",
                f"Maximum number of tiers ({AnnotationSet.MAX_TIERS}) reached."
            )
            return

        name, ok = QInputDialog.getText(
            self, "Add Tier", "Tier name:",
            text=f"Tier {self._annotations.num_tiers + 1}"
        )
        if ok and name:
            self._annotations.add_tier(name)
            self._annotation_editor.set_annotations(self._annotations)
            self._clear_redo()  # the tiers changed outside undo: nothing to redo
            self._refresh_spectrogram_annotations()
            self._status_bar.showMessage(f"Added tier: {name}")

    def _remove_tier(self):
        """Remove the active annotation tier."""
        if self._refuse_in_doc("Tiers can't be removed"):
            return
        if self._annotations is None or self._annotations.num_tiers == 0:
            QMessageBox.warning(self, "Remove Tier", "No tiers to remove.")
            return

        tier = self._annotations.active_tier
        if tier is None:
            return

        reply = QMessageBox.question(
            self, "Remove Tier",
            f"Remove tier '{tier.name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._annotations.remove_tier(self._annotations.active_tier_index)
            self._annotation_editor.set_annotations(self._annotations)
            self._clear_redo()  # the tiers changed outside undo: nothing to redo
            self._refresh_spectrogram_annotations()
            self._status_bar.showMessage(f"Removed tier: {tier.name}")

    def _rename_tier(self):
        """Rename the active annotation tier."""
        if self._refuse_in_doc("Tiers can't be renamed"):
            return
        if self._annotations is None or self._annotations.num_tiers == 0:
            QMessageBox.warning(self, "Rename Tier", "No tiers to rename.")
            return

        tier = self._annotations.active_tier
        if tier is None:
            return

        name, ok = QInputDialog.getText(
            self, "Rename Tier", "New name:", text=tier.name
        )
        if ok and name:
            old_name = tier.name
            self._annotations.rename_tier(self._annotations.active_tier_index, name)
            self._annotation_editor.refresh()
            self._refresh_spectrogram_annotations()
            self._status_bar.showMessage(f"Renamed tier: {old_name} → {name}")

    def _add_boundary_at_cursor(self):
        """Add a boundary at the current cursor position."""
        self._annotation_editor.add_boundary_at_cursor()

    def _remove_nearest_boundary(self):
        """Remove the boundary nearest to the cursor."""
        self._annotation_editor.remove_nearest_boundary()

    def _play_interval_at_cursor(self):
        """Play the interval at the current cursor position."""
        self._annotation_editor.play_interval_at_cursor()

    # -------------------------------------------------------------------
    # Audio editing: Ctrl+X / Ctrl+V / undo
    # -------------------------------------------------------------------

    def _refresh_after_audio_edit(self) -> None:
        """Common post-edit refresh for cut / paste / their undo paths.

        Rewrites the working temp wav, drops the feature-tile cache,
        retriggers spectrogram + feature extraction, refreshes the
        waveform and annotation x-range, clears UI selection.
        Does NOT touch ``_is_audio_dirty`` (caller decides).
        """
        if self._audio_data is None:
            return
        # Rewrite the working temp file before invalidating caches —
        # subprocess workers about to start need the fresh mtime.
        self._rewrite_working_file()

        # Drop everything in the tile cache.  An ideal optimisation
        # would keep tiles whose tile_end <= cut_start (or tile_start
        # >= insert_end after a paste), but the path-mtime change
        # makes them unreachable under the new params key anyway.
        self._feature_cache.invalidate_except(None)
        self._active_params = None
        self._last_applied_render = None
        # Speaker pre-pass cache stays — geometry of the speaker
        # didn't change with an in-memory cut/paste.

        # Refresh waveform (rebuilds trace + sets new x range).
        self._waveform.set_audio_data(self._audio_data)
        # Annotation editor x-range sync.
        if self._annotations is not None:
            new_dur = self._audio_data.duration
            # ``AnnotationSet.duration`` setter already shrinks per-tier
            # ranges, but on cut we already shrunk those by hand; here
            # we just keep the overall set's ``_duration`` in sync.
            self._annotations._duration = new_dur
            self._annotation_editor.set_x_range(0, new_dur)
            self._annotation_editor.refresh()
            self._refresh_spectrogram_annotations()
        # Selection is no longer meaningful at the old coordinates.
        self._waveform.clear_selection()
        self._spectrogram.clear_selection()
        # Hide the inline label editor — it pinned to a now-stale
        # interval geometry.
        self._annotation_editor._hide_text_editor()

        # Refeed the player so its end_time matches the new duration.
        self._player.set_audio_data(self._audio_data)

        # Retrigger spectrogram + features for the (now smaller/larger)
        # visible window.
        view_start, view_end = self._waveform.get_view_range()
        # Clamp to new duration.
        new_dur = self._audio_data.duration
        if view_end > new_dur:
            view_end = new_dur
        if view_start >= view_end:
            view_start = 0.0
            view_end = new_dur
        self._waveform.setXRange(view_start, view_end)
        # The spectrogram image is of the pre-edit audio.  Left in place,
        # the coverage check below would keep it (the view barely moved),
        # and everything after an early edit would be drawn at its old
        # time.  Drop it, and drop any computation still running on the
        # old audio so its result can't land after this refresh.
        self._spectrogram.clear_spectrogram()
        self._discard_inflight_spectrogram()
        self._check_spectrogram_threshold(view_start, view_end)
        self._start_feature_extraction()

    def _discard_inflight_spectrogram(self) -> None:
        thread = self._spectrogram_thread
        if thread is None or not thread.isRunning():
            return
        for sig, slot in ((thread.finished, self._on_spectrogram_computed),
                          (thread.error, self._on_spectrogram_error)):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass

    def _do_cut(self):
        """Ctrl+X — remove the selection from audio + annotations + points."""
        if self._audio_data is None:
            return
        if self._doc.active():
            self._status_bar.showMessage(
                "Cut refused: it would shift a .mzd document's times (export it as a TextGrid first)", 6000)
            return
        sel = self._waveform.get_selection()
        if sel is None:
            self._status_bar.showMessage("Cut: no selection", 3000)
            return
        t1, t2 = sel
        # Clamp to valid range.
        t1 = max(0.0, min(self._audio_data.duration, t1))
        t2 = max(0.0, min(self._audio_data.duration, t2))
        if t2 <= t1:
            self._status_bar.showMessage("Cut: empty selection", 3000)
            return
        if (t2 - t1) >= (self._audio_data.duration - 1e-3):
            self._status_bar.showMessage(
                "Cut: selection covers entire file (refused)", 3000
            )
            return
        delta = t2 - t1

        entry = self._apply_cut(t1, t2)

        # Stash on clipboard (relative times) and undo stack.
        self._audio_clipboard = AudioClipboard(
            samples=entry.samples_removed,
            sample_rate=self._audio_data.sample_rate,
            channels=self._audio_data.channels,
            duration=delta,
            boundaries_per_tier={
                name: [(b - t1, label) for (b, label) in dropped]
                for name, dropped in entry.boundaries_per_tier.items()
            },
            data_points=[(p.time - t1, p.frequency) for p in entry.data_points_dropped],
        )
        self._audio_undo_stack.append(entry)
        self._record_action('audio_cut')

        # Refresh + retrigger.
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage(
            f"Cut {delta*1000:.0f} ms; clipboard ready (Ctrl+V to paste)",
            3000,
        )

    def _apply_cut(self, t1: float, t2: float) -> _CutEntry:
        """Remove [t1, t2) from the audio, the tiers (later boundaries shift
        left) and the data points; the undo payload.  No refresh, no
        clipboard (the cut and its redo share this)."""
        delta = t2 - t1

        # Stop player so it doesn't read partially-mutated samples.
        self._player.stop()
        self._annotation_editor._hide_text_editor()

        # The data point signals of the cut aren't actions of their own
        was, self._is_undoing = self._is_undoing, True
        try:
            # 1. Audio.
            samples_removed = self._audio_data.cut_range(t1, t2)

            # 2. Annotations: per tier, the dropped boundaries with
            #    absolute times (for undo).
            boundaries_per_tier: dict = {}
            if self._annotations is not None:
                for tier in self._annotations.get_tiers():
                    dropped = tier.remove_boundaries_in(t1, t2)
                    tier.shift_boundaries_after(t1, -delta)
                    boundaries_per_tier[tier.name] = list(dropped)

            # 3. Data points.
            dropped_points = self._spectrogram.apply_cut(t1, t2)
        finally:
            self._is_undoing = was

        return _CutEntry(
            samples_removed=samples_removed,
            start_time=t1,
            end_time=t2,
            boundaries_per_tier=boundaries_per_tier,
            data_points_dropped=dropped_points,
        )

    def _do_paste(self):
        """Ctrl+V — insert clipboard contents at the waveform cursor."""
        if self._audio_data is None:
            return
        if self._doc.active():
            self._status_bar.showMessage(
                "Paste refused: it would shift a .mzd document's times (export it as a TextGrid first)", 6000)
            return
        clip = self._audio_clipboard
        if clip is None:
            self._status_bar.showMessage("Paste: clipboard empty", 3000)
            return
        if clip.sample_rate != self._audio_data.sample_rate:
            self._status_bar.showMessage(
                f"Paste refused: clipboard sample rate {clip.sample_rate} Hz "
                f"≠ current {self._audio_data.sample_rate} Hz", 5000
            )
            return
        if clip.channels != self._audio_data.channels:
            self._status_bar.showMessage(
                f"Paste refused: channel count mismatch "
                f"({clip.channels} vs {self._audio_data.channels})", 5000
            )
            return

        t = self._waveform.get_cursor_position()
        t = max(0.0, min(self._audio_data.duration, t))
        delta = clip.duration

        # Paste deliberately drops labels: stitching them back into
        # the surrounding interval sequence is ambiguous (whose label
        # absorbs the paste? what about straddlers?), so we only carry
        # the timing structure across.  The user re-labels.
        entry = _PasteEntry(
            insert_time=t, insert_duration=delta,
            samples=clip.samples,
            boundaries_per_tier={name: [(rt, "") for rt, _label in rel]
                                 for name, rel in clip.boundaries_per_tier.items()},
            data_points=list(clip.data_points),
        )
        self._apply_paste(entry)

        # Undo entry.
        self._audio_undo_stack.append(entry)
        self._record_action('audio_paste')

        # Refresh.
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage(
            f"Pasted {delta*1000:.0f} ms at {t:.3f}s", 3000,
        )

    def _apply_paste(self, entry: _PasteEntry) -> None:
        """Insert ``entry``'s clip at its time: samples, the tiers' boundaries
        (later ones shift right) and the data points.  No refresh (the
        paste and its redo share this)."""
        t, delta = entry.insert_time, entry.insert_duration

        self._player.stop()
        self._annotation_editor._hide_text_editor()

        was, self._is_undoing = self._is_undoing, True
        try:
            # 1. Audio.
            self._audio_data.insert_samples(t, entry.samples)

            # 2. Annotations: shift, then insert the clip's boundaries.
            if self._annotations is not None:
                entry.tiers_before = {tier.name: tier.snapshot()
                                      for tier in self._annotations.get_tiers()}
                for tier in self._annotations.get_tiers():
                    tier.shift_boundaries_after(t, +delta)
                    tier.insert_boundaries_at(
                        t, list(entry.boundaries_per_tier.get(tier.name, [])))

            # 3. Data points.
            self._spectrogram.apply_paste(t, delta, entry.data_points or [])
        finally:
            self._is_undoing = was

    def _undo_audio_cut(self) -> bool:
        """Undo a cut: re-insert removed samples + boundaries + points."""
        if self._doc.active():
            # the cut / paste predates the document: undoing it would shift the
            # audio under the document's times (cut and paste are refused in doc mode)
            self._status_bar.showMessage(
                "Audio undo / redo skipped: a .mzd document is open over this recording", 6000)
            return False
        if not self._audio_undo_stack or self._audio_data is None:
            return False
        entry = self._audio_undo_stack.pop()
        if not isinstance(entry, _CutEntry):
            # Wrong entry type — push it back so the dispatcher can
            # match a different tag next time.
            self._audio_undo_stack.append(entry)
            return False

        self._player.stop()
        self._annotation_editor._hide_text_editor()

        # 1. Restore audio.
        self._audio_data.insert_samples(entry.start_time, entry.samples_removed)
        delta = entry.end_time - entry.start_time

        # 2. Annotations.
        if self._annotations is not None:
            for tier in self._annotations.get_tiers():
                tier.shift_boundaries_after(entry.start_time, +delta)
                rel = entry.boundaries_per_tier.get(tier.name, [])
                # Saved as absolute pre-cut times → use absolute insert.
                tier.insert_boundaries_at(0.0, rel)

        # 3. Data points.
        # Order matters: shift surviving (pre-cut survivors got
        # shifted left by +delta during the original cut; reverse
        # that BEFORE we re-insert the dropped points so they
        # don't get caught by the blanket shift).
        self._spectrogram._data_points.shift_points_after(
            entry.start_time, +delta,
        )
        # Refresh visuals for the shifted survivors.
        for p in self._spectrogram._data_points.points:
            item = self._spectrogram._data_point_items.get(p.id)
            if item is not None:
                item.set_position(p.time, p.frequency)
        # Then reinsert the dropped points at their original
        # absolute times (which fall inside the now-restored
        # cut window).
        self._spectrogram.reinsert_dropped_points(entry.data_points_dropped)

        self._audio_redo_stack.append(entry)
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage("Undo: cut restored", 3000)
        return True

    def _undo_audio_paste(self) -> bool:
        """Undo a paste: cut out the inserted region (no clipboard mutation)."""
        if self._doc.active():
            # the cut / paste predates the document: undoing it would shift the
            # audio under the document's times (cut and paste are refused in doc mode)
            self._status_bar.showMessage(
                "Audio undo / redo skipped: a .mzd document is open over this recording", 6000)
            return False
        if not self._audio_undo_stack or self._audio_data is None:
            return False
        entry = self._audio_undo_stack.pop()
        if not isinstance(entry, _PasteEntry):
            self._audio_undo_stack.append(entry)
            return False

        self._player.stop()
        self._annotation_editor._hide_text_editor()

        t1 = entry.insert_time
        t2 = entry.insert_time + entry.insert_duration
        # Cut out — discard returned samples (we're undoing, not stashing).
        self._audio_data.cut_range(t1, t2)
        delta = t2 - t1

        if self._annotations is not None:
            before = entry.tiers_before or {}
            for tier in self._annotations.get_tiers():
                if tier.name in before:
                    tier.restore(before[tier.name])
                else:
                    tier.remove_boundaries_in(t1, t2)
                    tier.shift_boundaries_after(t1, -delta)

        was, self._is_undoing = self._is_undoing, True
        try:
            self._spectrogram.apply_cut(t1, t2)
        finally:
            self._is_undoing = was

        self._audio_redo_stack.append(entry)
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage("Undo: paste reverted", 3000)
        return True

    def _redo_audio_cut(self) -> bool:
        """Redo a cut: the same range out again (the clipboard is left as it is)."""
        if self._doc.active():
            # the cut / paste predates the document: undoing it would shift the
            # audio under the document's times (cut and paste are refused in doc mode)
            self._status_bar.showMessage(
                "Audio undo / redo skipped: a .mzd document is open over this recording", 6000)
            return False
        if not self._audio_redo_stack or self._audio_data is None:
            return False
        entry = self._audio_redo_stack[-1]
        if not isinstance(entry, _CutEntry):
            return False
        self._audio_redo_stack.pop()
        self._audio_undo_stack.append(self._apply_cut(entry.start_time, entry.end_time))
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage("Redo: cut", 3000)
        return True

    def _redo_audio_paste(self) -> bool:
        """Redo a paste: the same clip at the same time again."""
        if self._doc.active():
            # the cut / paste predates the document: undoing it would shift the
            # audio under the document's times (cut and paste are refused in doc mode)
            self._status_bar.showMessage(
                "Audio undo / redo skipped: a .mzd document is open over this recording", 6000)
            return False
        if not self._audio_redo_stack or self._audio_data is None:
            return False
        entry = self._audio_redo_stack[-1]
        if not isinstance(entry, _PasteEntry) or entry.samples is None:
            return False
        self._audio_redo_stack.pop()
        self._apply_paste(entry)
        self._audio_undo_stack.append(entry)
        self._refresh_after_audio_edit()
        self._mark_audio_dirty()
        self._status_bar.showMessage("Redo: paste", 3000)
        return True

    def _mark_dirty(self, *args):
        """Mark annotations as having unsaved changes."""
        if not self._is_dirty:
            self._is_dirty = True
            self._update_window_title()

    def _mark_audio_dirty(self):
        """Mark the audio buffer as edited but unsaved."""
        if not self._is_audio_dirty:
            self._is_audio_dirty = True
            self._update_window_title()

    @property
    def _extraction_path(self) -> str | None:
        """Path used by all subprocess feature/spectrogram workers.

        Returns the working temp wav when an in-memory edit has been
        materialised; otherwise the user's loaded file.  The mtime
        difference between consecutive working-file rewrites is what
        invalidates the feature tile cache (``make_params_key``
        already keys on ``(file_path, mtime, …)``).
        """
        if self._working_audio_path is not None:
            return str(self._working_audio_path)
        return self._current_file_path

    def _ensure_working_path(self) -> Path | None:
        """Allocate the per-session working wav path on first edit.

        File contents are written by ``_rewrite_working_file``.  This
        only reserves the path so subprocess workers see a stable
        location for the lifetime of the session.
        """
        if self._working_audio_path is not None:
            return self._working_audio_path
        if self._audio_data is None:
            return None
        suffix = uuid.uuid4().hex[:8]
        self._working_audio_path = (
            _WORKING_WAV_DIR / f"{_WORKING_WAV_PREFIX}{os.getpid()}-{suffix}.wav"
        )
        return self._working_audio_path

    def _rewrite_working_file(self) -> None:
        """Write current ``_audio_data.samples`` to the working wav.

        Synchronous so the file's new mtime is visible to the next
        feature/spectrogram retrigger.  Subprocess workers re-read on
        every call, so they pick up the new content immediately.
        """
        if self._audio_data is None:
            return
        path = self._ensure_working_path()
        if path is None:
            return
        import soundfile as sf
        sf.write(str(path), self._audio_data.samples, self._audio_data.sample_rate)

    def _cleanup_working_file(self) -> None:
        """Remove this session's working wav, if any."""
        if self._working_audio_path is None:
            return
        try:
            self._working_audio_path.unlink(missing_ok=True)
        except OSError:
            pass
        self._working_audio_path = None

    def _on_annotation_changed(self, *args):
        """Track annotation changes for global undo ordering."""
        if self._is_undoing:
            return  # Don't track changes during undo
        self._record_action('annotation')
        self._annotations_edited()

    def _annotations_edited(self, *args):
        """The tiers changed (any edit, or its undo): dirty, and review mode keeps them."""
        self._mark_dirty()
        if self._review_panel is not None:
            self._review_panel.annotations_edited()

    def _on_data_point_changed(self, *args):
        """Track data point changes for global undo ordering."""
        if self._is_undoing:
            return  # Don't track changes during undo
        self._record_action('data_point')
        self._mark_dirty()

    def _update_window_title(self):
        """Update window title to show file name and dirty state."""
        title = "Ozen"
        if self._current_file_path:
            title = f"Ozen - {Path(self._current_file_path).name}"
        if self._textgrid_path:
            title += f" [{Path(self._textgrid_path).name}]"
        # ``*`` for unsaved TextGrid, ``+`` for unsaved audio edits.
        if self._is_dirty:
            title += " *"
        if self._is_audio_dirty:
            title += " +"
        self.setWindowTitle(title)

    def _auto_save(self):
        """Auto-save annotations to a backup file."""
        if self._annotations is None or self._annotations.num_tiers == 0:
            return
        if not self._is_dirty:
            return

        # Determine backup path
        if self._textgrid_path:
            backup_path = self._textgrid_path + ".autosave"
        elif self._current_file_path:
            backup_path = Path(self._current_file_path).stem + ".TextGrid.autosave"
            backup_path = str(Path(self._current_file_path).parent / backup_path)
        else:
            # Use temp directory
            backup_path = os.path.join(tempfile.gettempdir(), "ozen_autosave.TextGrid")

        try:
            if self._doc.active():
                if not self._textgrid_path:
                    backup_path = re.sub(r'\.TextGrid\.autosave$', '.mzd.autosave', str(backup_path))
                self._doc.save(backup_path)
            else:
                write_textgrid(self._annotations, backup_path)
            self._status_bar.showMessage(f"Auto-saved to {Path(backup_path).name}", 3000)
        except Exception as e:
            self._status_bar.showMessage(f"Auto-save failed: {e}", 5000)

    # ------------------------------------------------------------------
    # Display mirror (second screen)

    def _mirror_default_screen(self):
        """The screen to mirror to: last used, else any non-main screen."""
        from PyQt6.QtGui import QGuiApplication
        screens = QGuiApplication.screens()
        for screen in screens:
            if screen.name() == self._mirror_screen_name:
                return screen
        here = self.screen()
        others = [s for s in screens if s is not here]
        return others[0] if others else here

    def _populate_mirror_menu(self):
        from PyQt6.QtGui import QGuiApplication
        self._mirror_menu.clear()
        here = self.screen()
        for screen in QGuiApplication.screens():
            geom = screen.geometry()
            label = f"{screen.name()} ({geom.width()}×{geom.height()})"
            if screen is here:
                label += " — this window"
            action = self._mirror_menu.addAction(label)
            action.triggered.connect(
                lambda _=False, sc=screen: self._show_mirror(sc))

    def _show_mirror(self, screen):
        if self._mirror_window is None:
            self._mirror_window = MirrorWindow(
                [self._waveform, self._spectrogram, self._annotation_editor],
                self)
            self._mirror_window.fullscreen_changed = (
                self._mirror_fullscreen_action.setChecked)
        self._mirror_screen_name = screen.name()
        # On the main window's own screen a full-screen mirror would
        # cover the work; use a normal window (handy for screen sharing).
        fullscreen = screen is not self.screen()
        self._mirror_freeze_action.setChecked(False)
        self._mirror_window.show_on(screen, fullscreen=fullscreen)
        self._mirror_freeze_action.setEnabled(True)
        self._mirror_fullscreen_action.setEnabled(True)
        self._mirror_fullscreen_action.setChecked(fullscreen)
        self._sync_lead_in_default()
        # Keep keyboard focus here, not on the mirror.
        self.activateWindow()
        self.raise_()
        self._status_bar.showMessage(
            f"Mirroring to {screen.name()} — F5 hide, Shift+F5 full screen, "
            "F6 freeze", 4000)

    def _toggle_mirror(self):
        if self._mirror_window is not None and self._mirror_window.isVisible():
            self._mirror_freeze_action.setChecked(False)
            self._mirror_window.hide()
            self._mirror_freeze_action.setEnabled(False)
            self._mirror_fullscreen_action.setEnabled(False)
            self._sync_lead_in_default()
            self._status_bar.showMessage("Mirror hidden", 2000)
        else:
            self._show_mirror(self._mirror_default_screen())

    def _sync_lead_in_default(self):
        """Lead-in defaults to on while mirroring to another screen."""
        if self._lead_in_manual:
            return
        mirror = self._mirror_window
        remote = (mirror is not None and mirror.isVisible()
                  and mirror.screen() is not self.screen())
        self._lead_in_check.setChecked(remote)

    def _on_lead_in_clicked(self):
        # A click by the user (not the automatic default) sticks
        self._lead_in_manual = True

    def _on_lead_in_toggled(self, checked: bool):
        self._player.lead_in_enabled = checked

    def _set_mirror_fullscreen(self, fullscreen: bool):
        if self._mirror_window is None or not self._mirror_window.isVisible():
            return
        self._mirror_window.set_fullscreen(fullscreen)
        # Keep keyboard focus here, not on the mirror.
        self.activateWindow()
        self.raise_()

    def _set_mirror_frozen(self, frozen: bool):
        if self._mirror_window is None:
            return
        self._mirror_window.set_frozen(frozen)
        if self._mirror_window.isVisible():
            self._status_bar.showMessage(
                "Mirror frozen" if frozen else "Mirror live", 2000)

    # ------------------------------------------------------------------
    # Review mode (ozen/ui/review_panel.py drives these)

    def _open_review_dialog(self):
        start_dir = self.review_setting('last_dir', '') or ''
        path, _ = QFileDialog.getOpenFileName(
            self, "Review a Results Table", start_dir,
            "Tables (*.csv *.tsv *.txt *.tab);;All Files (*)")
        if path:
            self.review_set_setting('last_dir', str(Path(path).parent))
            self.open_review_table(path)

    def _open_review_folder_dialog(self):
        start_dir = self.review_setting('last_dir', '') or ''
        folder = QFileDialog.getExistingDirectory(self, "Review a Folder", start_dir)
        if folder:
            self.review_set_setting('last_dir', folder)
            self.open_review_folder(folder)

    def open_review_folder(self, folder: str) -> bool:
        """Review the table at the top of ``folder``, finding recordings anywhere in it."""
        from ..review.session import ReviewError, folder_files, table_in_folder
        try:
            pick = table_in_folder(folder)
        except ReviewError as e:
            QMessageBox.warning(self, "Review a Folder", str(e))
            return False
        table = pick.table
        if table is None:
            names = [Path(c).name for c in pick.choose]
            name, ok = QInputDialog.getItem(
                self, "Review a Folder",
                f"{Path(folder).name} has several tables. Which one do you want to review?",
                names, 0, False)
            if not ok:
                return False
            table = pick.choose[names.index(name)]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pool = folder_files(folder)
        finally:
            QApplication.restoreOverrideCursor()
        return self.open_review_table(table, pool)

    def open_review_table(self, path: str, pool: Optional[list] = None) -> bool:
        """Start reviewing a results table, or a folder holding one (also ``--review``)."""
        if pool is None and Path(path).is_dir():
            return self.open_review_folder(path)
        if self._review_panel is None:
            from .review_panel import ReviewPanel
            self._review_panel = ReviewPanel(self)
            self._review_dock = QDockWidget("Review", self)
            self._review_dock.setObjectName("review_dock")
            self._review_dock.setFeatures(
                QDockWidget.DockWidgetFeature.DockWidgetMovable
                | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
            self._review_dock.setWidget(self._review_panel)
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._review_dock)
            self.resizeDocks([self._review_dock], [260], Qt.Orientation.Vertical)
        had_session = self._review_panel.session is not None
        self._review_dock.show()
        ok = self._review_panel.load(path, pool)
        if not ok and not had_session:
            self._review_dock.hide()
        return ok

    def review_closed(self):
        if self._review_dock is not None:
            self._review_dock.hide()
        self._spectrogram.setFocus()

    def review_setting(self, name: str, default=None):
        try:
            v = self._settings().value(f"review/{name}", default)
        except Exception:
            return default
        if isinstance(default, bool) and isinstance(v, str):
            return v.lower() == 'true'
        return v

    def review_set_setting(self, name: str, value) -> None:
        try:
            self._settings().setValue(f"review/{name}", value)
        except Exception:
            pass

    def review_duration(self) -> float | None:
        return self._audio_data.duration if self._audio_data is not None else None

    def review_is_current(self, path: str) -> bool:
        if self._audio_data is None or not self._current_file_path:
            return False
        try:
            return Path(self._current_file_path).resolve() == Path(path).resolve()
        except OSError:
            return False

    def review_leave_row(self) -> None:
        """Before showing another row: finish any label edit and drop the interval selection.

        An open inline label box keeps the keyboard (review keys would type
        into the label), and a selected interval takes printable keys.
        """
        ed = self._annotation_editor
        if ed.is_editing_text() or ed.get_selected_interval() is not None:
            ed.deselect_interval()

    def review_load_recording(self, audio: str, textgrid: str | None) -> tuple[bool, str]:
        """Open a row's recording (and TextGrid).  ``(ok, why not)``."""
        if not self._confirm_unsaved("opening the next recording"):
            return False, "not opened (unsaved changes kept)"
        if not self._load_audio_file(audio):
            return False, f"could not open {Path(audio).name}"
        if textgrid:
            self._import_textgrid_file(textgrid)
        return True, ""

    def review_show(self, window: tuple[float, float], cursor: float,
                    selection: tuple[float, float] | None) -> None:
        """Show a row: view, cursor, selection (after the load settles, if one is under way)."""
        if self._analysis_starting:
            self._pending_review_view = (window, cursor, selection)
        else:
            self._apply_review_view(window, cursor, selection)

    def _apply_review_view(self, window, cursor, selection) -> None:
        self._waveform.setXRange(window[0], window[1], padding=0)
        # setXRange emits nothing when the range is unchanged (a short file
        # whose row window is the whole file), and right after a load
        # nothing else has started the spectrogram / features: check here.
        self._check_spectrogram_threshold(window[0], window[1])
        self._waveform.set_cursor_position(cursor)
        if selection is not None:
            self._waveform.set_selection(*selection)
        else:
            for w in (self._waveform, self._spectrogram, self._annotation_editor):
                w.clear_selection()

    def review_cursor(self) -> float:
        return self._waveform.get_cursor_position()

    def review_set_selection(self, start: float, end: float) -> None:
        """The open row's interval moved: its selection follows."""
        if self._pending_review_view is not None:
            window, cursor, _ = self._pending_review_view
            self._pending_review_view = (window, cursor, (start, end))
        else:
            self._waveform.set_selection(start, end)

    def review_annotations(self):
        """The open tiers (an ``AnnotationSet``), or None."""
        return self._annotations

    def review_current_files(self) -> tuple[str | None, str | None]:
        """The open recording and the TextGrid it was opened with."""
        return self._current_file_path, self._textgrid_path

    def review_document(self):
        """The open .mzd document (a ``DocEditor``) when the editor shows one, else None."""
        return self._doc if self._doc.active() else None

    def review_move_boundary(self, tier_idx: int, k: int, t: float) -> bool:
        """Move boundary k of a tier (linked when linking is on) as one undo step."""
        return self._annotation_editor.move_boundary_to(tier_idx, k, t)

    def review_edits_saved(self, path) -> None:
        """Review mode wrote the edited tiers to their sidecar: nothing left unsaved."""
        if self._is_dirty:
            self._is_dirty = False
            self._update_window_title()
        self._status_bar.showMessage(f"Edited annotations saved to {Path(path).name}", 3000)

    def review_set_cursor(self, t: float) -> None:
        self._waveform.set_cursor_position(t)

    def review_return_focus(self) -> None:
        self._spectrogram.setFocus()

    def review_analysis_busy(self) -> bool:
        """Whether the view's spectrogram / features are still on their way."""
        if self._analysis_starting or self._pending_review_view is not None:
            return True
        if self._pending_feature_extraction is not None:
            return True
        timer = self._spectrogram_debounce_timer
        if timer is not None and timer.isActive():
            return True
        if self._spectrogram_thread is not None and self._spectrogram_thread.isRunning():
            return True
        if (self._vowel_overlay_thread is not None
                and self._vowel_overlay_thread.isRunning()):
            return True
        # Visible tiles still on their way (a failed tile is no longer pending)
        params, view = self._active_params, self._current_view_range
        if params is not None and view is not None:
            return any(self._feature_cache.is_pending(params, i)
                       for i in self._feature_cache.tile_indices(*view)
                       if not self._feature_cache.has(params, i))
        return False

    def _annotation_changes(self, limit: int = 4) -> list[str]:
        """What differs from the TextGrid on disk, briefly (for the save prompt)."""
        if self._annotations is None:
            return []
        if not self._textgrid_path or not os.path.exists(self._textgrid_path):
            return ["new annotations, never saved"]
        if self._doc.active():
            return ["the .mzd document was edited"]
        try:
            saved = read_textgrid(self._textgrid_path)
        except Exception:
            return []
        out: list[str] = []
        now = self._annotations
        if now.num_tiers != saved.num_tiers:
            out.append(f"{saved.num_tiers} → {now.num_tiers} tiers")
        for k in range(min(now.num_tiers, saved.num_tiers)):
            a, b = saved.get_tier(k), now.get_tier(k)
            if a.name != b.name:
                out.append(f'tier "{a.name}" renamed "{b.name}"')
            if len(a.get_all_times()) != len(b.get_all_times()) or any(
                    abs(x - y) > 1e-6 for x, y in zip(a.get_all_times(), b.get_all_times())):
                out.append(f'tier "{b.name}": boundaries changed '
                           f'({len(a.get_all_times()) - 2} → {len(b.get_all_times()) - 2})')
                continue
            for i in range(b.num_intervals):
                old, new = a.get_interval_text(i), b.get_interval_text(i)
                if old != new:
                    t = b.get_interval(i)
                    out.append(f'tier "{b.name}", {t.start:.3f}–{t.end:.3f} s: "{old}" → "{new}"')
                    if len(out) >= limit:
                        return out
        return out[:limit]

    def _confirm_unsaved(self, before: str = "closing") -> bool:
        """Offer to save unsaved annotations / audio edits; False = stay put."""
        if not (self._is_dirty or self._is_audio_dirty):
            return True
        parts = []
        if self._is_dirty:
            parts.append("annotations")
        if self._is_audio_dirty:
            parts.append("audio edits")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Unsaved Changes")
        box.setText(f"You have unsaved {' and '.join(parts)}. "
                    f"Do you want to save them before {before}?")
        changes = self._annotation_changes() if self._is_dirty else []
        if changes:
            box.setInformativeText("Changed: " + "; ".join(changes))
        save_btn = box.addButton(QMessageBox.StandardButton.Save)
        dont_btn = box.addButton("Don't Save", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        reply = (QMessageBox.StandardButton.Save if clicked is save_btn
                 else QMessageBox.StandardButton.Discard if clicked is dont_btn
                 else QMessageBox.StandardButton.Cancel)

        if reply == QMessageBox.StandardButton.Save:
            audio_choice = self._save_textgrid()
            # Not if the save was cancelled or failed; audio left unsaved
            # on purpose ("Don't Save Audio") is fine.
            return not (audio_choice == 'cancel' or self._is_dirty
                        or (self._is_audio_dirty and audio_choice != 'skip'))
        return reply == QMessageBox.StandardButton.Discard

    def closeEvent(self, event):
        """Handle window close - prompt if unsaved changes."""
        if self._review_panel is not None:
            # Writes the review's edited TextGrid (a sidecar), so it isn't asked about
            self._review_panel.save()
        if not self._confirm_unsaved("closing"):
            event.ignore()
            return
        if self._review_panel is not None:
            self._review_panel.shutdown()

        # The mirror holds views on the display widgets' scenes; destroy
        # it now, while everything is alive.  deleteLater() is not enough:
        # the event loop may already be gone when it would run, leaving the
        # mirror to interpreter teardown (observed segfaults).
        if self._mirror_window is not None:
            from PyQt6 import sip
            self._mirror_window.detach()
            self._mirror_window.close()
            sip.delete(self._mirror_window)
            self._mirror_window = None

        # Stop playback and timers
        self._player.stop()
        self._playback_timer.stop()
        self._autosave_timer.stop()

        # Shutdown order matters: any QThread still running when the
        # window starts tearing down may emit signals into a destroyed
        # MainWindow and segfault.  We:
        #   1. Disconnect every background thread's signals first — so
        #      their emits become no-ops even if they land after the
        #      window is gone.
        #   2. Tell the feature dispatcher to stop accepting work.
        #   3. Terminate running subprocess workers via the shared
        #      pool — this raises ``BrokenProcessPool`` inside any
        #      blocked ``future.result()`` so QThreads unblock.
        #   4. Wait briefly for QThreads to actually exit.
        for attr_name, signals in (
            ('_feature_worker', ('tile_ready', 'tile_error')),
            ('_spectrogram_thread', ('finished', 'error')),
            ('_vowel_overlay_thread', ('finished', 'error')),
            ('_speaker_thread', ('result_ready', 'error')),
        ):
            thread = getattr(self, attr_name, None)
            if thread is None:
                continue
            for sig_name in signals:
                try:
                    getattr(thread, sig_name).disconnect()
                except (TypeError, RuntimeError, AttributeError):
                    pass
        plugin_jobs = list(self._plugin_jobs)
        for job in plugin_jobs:
            for sig in (job.result_ready, job.error, job.finished):
                try:
                    sig.disconnect()
                except (TypeError, RuntimeError):
                    pass
        try:
            self._feature_worker.stop()
        except Exception:
            pass
        shutdown_subprocess_pool()
        # Wait (briefly) for threads.  If any stays stuck past the
        # timeout, the process is about to exit anyway; the OS reaps
        # it.  This is a belt-and-braces guard rather than a hard
        # correctness requirement now that signals are disconnected.
        for thread in [getattr(self, attr_name, None) for attr_name in (
                '_feature_worker', '_spectrogram_thread',
                '_vowel_overlay_thread', '_speaker_thread')] + plugin_jobs:
            if thread is None:
                continue
            try:
                thread.wait(500)
            except Exception:
                pass

        # Clean up autosave file if it exists and we saved successfully
        if not self._is_dirty:
            if self._textgrid_path:
                autosave_path = self._textgrid_path + ".autosave"
                if os.path.exists(autosave_path):
                    try:
                        os.remove(autosave_path)
                    except OSError:
                        pass

        # Working temp wav: always remove (after pool shutdown so no
        # subprocess can still be reading it).
        self._cleanup_working_file()

        event.accept()

    def eventFilter(self, obj, event):
        """Filter events to catch key presses globally."""
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            modifiers = event.modifiers()

            ctrl_or_meta = (modifiers == Qt.KeyboardModifier.ControlModifier or
                           modifiers == Qt.KeyboardModifier.MetaModifier)

            # Inline label-edit takes priority — Ctrl+X / Ctrl+V there
            # mean text cut/paste, not audio cut/paste.  Same for
            # Ctrl+C (still data-point TSV outside the editor).
            if self._annotation_editor.is_editing_text():
                if key == Qt.Key.Key_Escape:
                    self._annotation_editor._hide_text_editor()
                    self._annotation_editor.deselect_interval()
                    return True
                # Let the QLineEdit handle everything else, including
                # Ctrl+X / Ctrl+V for text editing.
                return False

            # Any other text field (review comment / search, spin boxes):
            # its keys are its own -- no audio cut/paste, undo or playback.
            if _is_text_input(QApplication.focusWidget()):
                return False

            # Review mode keys (PageDown/PageUp, ] [, O B U, C, T).  With an
            # interval selected, printable keys go to its label instead.
            if (self._review_panel is not None
                    and self._review_panel.handle_key(
                        event,
                        label_selected=self._annotation_editor.get_selected_interval() is not None)):
                return True

            # Audio cut / paste.  Outside the inline editor only.
            if ctrl_or_meta and key == Qt.Key.Key_X:
                self._do_cut()
                return True
            if ctrl_or_meta and key == Qt.Key.Key_V:
                self._do_paste()
                return True

            # Ctrl+C remains the data-point TSV copy (handled by the
            # spectrogram widget's keyPressEvent); Ctrl+A passes
            # through to whichever widget has focus.
            if ctrl_or_meta and key in (Qt.Key.Key_C, Qt.Key.Key_A):
                return False  # Let the event propagate normally

            # Check for Ctrl+Z (Windows/Linux) or Cmd+Z (Mac) for undo
            is_undo = (key == Qt.Key.Key_Z and ctrl_or_meta)

            if is_undo:
                self._global_undo()
                return True  # Event handled

            # Redo: Ctrl+Shift+Z / Ctrl+Y (Cmd on Mac)
            if _is_redo_key(event):
                self._global_redo()
                return True

            # Check if there's a selected interval but editor not shown yet
            selected = self._annotation_editor.get_selected_interval()
            if selected is not None:
                if key == Qt.Key.Key_Escape:
                    self._annotation_editor.deselect_interval()
                    return True
                elif key == Qt.Key.Key_Space:
                    self._annotation_editor.play_selected_interval()
                    return True

        return super().eventFilter(obj, event)

    @staticmethod
    def _dropped_review_path(event) -> str | None:
        """The folder or results table being dragged in, if it is one local item."""
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        if path.is_dir() or path.suffix.lower() in ('.csv', '.tsv'):
            return str(path)
        return None

    def dragEnterEvent(self, event):
        if self._dropped_review_path(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if self._dropped_review_path(event):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        path = self._dropped_review_path(event)
        if path is None:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        # After the drop returns, so the file manager isn't left waiting on dialogs
        QTimer.singleShot(0, lambda: self.open_review_table(path))

    def keyPressEvent(self, event):
        """Handle keyboard shortcuts."""
        key = event.key()
        mods = event.modifiers()
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        # Don't handle keys if text editor is active
        if self._annotation_editor.is_editing_text():
            super().keyPressEvent(event)
            return

        # Shift+arrows are reserved for selection extension and other
        # future uses — don't fall through to plain pan/zoom.  The
        # editor's keyPressEvent handles Shift+Left/Right when it has
        # focus; Shift+Up/Down are intentionally unbound for now.
        if shift and key in (Qt.Key.Key_Left, Qt.Key.Key_Right,
                             Qt.Key.Key_Up, Qt.Key.Key_Down):
            super().keyPressEvent(event)
            return

        # No selected interval or text editor not active - handle global shortcuts
        if key == Qt.Key.Key_Space:
            self._toggle_playback()
        elif key == Qt.Key.Key_Escape:
            self._stop_playback()
        elif key == Qt.Key.Key_Tab:
            # Play visible window
            if self._audio_data:
                start, end = self._waveform.get_view_range()
                start = max(0, start)
                end = min(self._audio_data.duration, end)
                self._player.play(start, end)
                self._playback_timer.start()
                self._play_btn.setText("❚❚ Pause")
        elif key == Qt.Key.Key_Left:
            self._pan_left()
        elif key == Qt.Key.Key_Right:
            self._pan_right()
        elif key == Qt.Key.Key_Up:
            self._zoom_in()
        elif key == Qt.Key.Key_Down:
            self._zoom_out()
        elif key == Qt.Key.Key_Z:
            self._zoom_to_selection()
        elif key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
            # Add boundary when no interval is selected
            self._add_boundary_at_cursor()
        elif key == Qt.Key.Key_Delete:
            # Remove boundary
            self._remove_nearest_boundary()
        else:
            super().keyPressEvent(event)
