"""What Ozen's window offers a plugin's dialogs and menu items."""

from __future__ import annotations

import traceback

from PyQt6.QtCore import QThread, pyqtSignal

from ..analysis.subprocess_pool import get_pool


class PoolJob(QThread):
    """Runs a picklable function in the shared worker pool."""

    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self._call = (func, args, kwargs)

    def run(self):
        func, args, kwargs = self._call
        try:
            self.result_ready.emit(get_pool().submit(func, *args, **kwargs).result())
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class PluginHost:
    """The open recording and its window, for one plugin (and its method)."""

    def __init__(self, window, method_id: str | None = None):
        #: The main window, as the parent for dialogs.
        self.window = window
        self.method_id = method_id

    @property
    def file_path(self) -> str | None:
        """The recording as the user opened it (None = nothing open)."""
        return self.window._current_file_path

    @property
    def audio_path(self) -> str | None:
        """The file to measure: a working copy once the audio was edited."""
        return self.window._extraction_path if self.file_path else None

    def tiers(self) -> list:
        annotations = self.window._annotations
        return annotations.get_tiers() if annotations is not None else []

    def status(self, text: str, ms: int = 0) -> None:
        self.window._status_bar.showMessage(text, ms)

    # ── the method's values for this recording ───────────────────────

    def prepared(self) -> dict:
        """What the method's ``prepare`` returned; {} until it has."""
        return self.window._prepared(self.method_id)

    def options(self) -> dict:
        """What the user chose in the method's Options for this recording."""
        return dict(self.window._method_options.get(self.method_id, {}))

    def settings(self) -> dict:
        """The method's settings as the window uses them now."""
        return self.window._method_settings(self.method_id)

    def ensure_prepared(self) -> None:
        self.window._ensure_speaker_estimation()

    def on_prepared(self, dialog, callback) -> None:
        """Call ``callback(prepared)`` if that is still running and finishes
        while *dialog* is open."""
        thread = self.window._speaker_thread
        if thread is None or not thread.isRunning():
            return

        def deliver(params):
            callback((params.get('prepared') or {}).get(self.method_id) or {})

        thread.result_ready.connect(deliver)

        # Disconnect when the dialog closes, so nothing reaches a destroyed
        # C++ widget.
        def cleanup(_):
            try:
                thread.result_ready.disconnect(deliver)
            except (TypeError, RuntimeError):
                pass
        dialog.finished.connect(cleanup)

    # ── work ─────────────────────────────────────────────────────────

    def run_job(self, func, *args, on_done, on_error, **kwargs) -> None:
        """``func(*args, **kwargs)`` in a worker process, then ``on_done(result)``
        or ``on_error(message)`` in the window's thread."""
        self.window._run_plugin_job(PoolJob(func, *args, **kwargs), on_done, on_error)
