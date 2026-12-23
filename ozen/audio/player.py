"""
Audio playback using sounddevice.

This module provides low-latency audio playback functionality using the
sounddevice library (Python bindings for PortAudio). It supports:
- Playing full files or selected regions
- Pause/resume functionality
- Position tracking with callbacks
- Thread-safe playback state management
"""

from __future__ import annotations

from typing import Optional, Callable
import logging
import threading
import time

import numpy as np
import sounddevice as sd

from .loader import AudioData
from ..config import config

log = logging.getLogger(__name__)


def _describe_output_device() -> str:
    """Name, host API and index of the output device sd.play() will use."""
    try:
        idx = sd.default.device[1]
        info = sd.query_devices(idx, 'output')
        hostapi = sd.query_hostapis(info['hostapi'])['name']
        return f"{info['name']!r} [{hostapi}, #{info['index']}]"
    except Exception as e:
        return f"<unknown: {e}>"


def _describe_system_sink() -> str:
    """The sound server's default output (Linux), where ALSA 'default' goes."""
    import shutil
    import subprocess
    if not shutil.which("pactl"):
        return "n/a"
    try:
        out = subprocess.run(["pactl", "get-default-sink"], capture_output=True,
                             text=True, timeout=1.0)
        return out.stdout.strip() or "?"
    except Exception as e:
        return f"<unknown: {e}>"


class AudioPlayer:
    """
    Audio playback controller using sounddevice.

    This class manages audio playback with support for:
    - Playing entire files or time-range selections
    - Pause/resume/stop controls
    - Real-time position tracking via callbacks
    - Thread-safe state management (audio runs on a separate thread)

    All PortAudio calls (sd.play/sd.stop) happen on the playback thread
    to avoid cross-thread races that cause double-free crashes.

    Attributes:
        is_playing: True if audio is currently playing
        current_time: Current playback position in seconds
    """

    def __init__(self):
        self._audio_data: AudioData | None = None
        self._is_playing: bool = False
        self._start_time: float = 0.0  # Start of playback region (seconds)
        self._end_time: float = 0.0    # End of playback region (seconds)
        self._playback_started_at: float = 0.0  # Wall clock time when playback started
        self._playback_offset: float = 0.0  # Position offset when playback started
        self._gain: float = 1.0  # Playback amplitude gain
        # Silence played before each playback so outputs that wake up
        # slowly (HDMI/DisplayPort monitors) don't swallow the start
        self.lead_in_enabled: bool = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # User-provided callbacks for playback events
        self._on_position_changed: Callable[[float], None] | None = None
        self._on_playback_finished: Callable[[], None] | None = None

    @property
    def gain(self) -> float:
        """Playback amplitude gain (1.0 = unity)."""
        return self._gain

    @gain.setter
    def gain(self, value: float):
        self._gain = max(0.0, value)

    def set_audio_data(self, audio_data: AudioData):
        """Set the audio data to play."""
        self.stop()
        self._audio_data = audio_data
        self._start_time = 0.0
        self._end_time = audio_data.duration
        self._playback_offset = 0.0

    def set_position_callback(self, callback: Callable[[float], None]):
        """Set callback for position updates during playback.

        Note: This callback is no longer called from the audio thread
        to avoid thread-safety issues. Use the current_time property
        with a QTimer for position updates instead.
        """
        self._on_position_changed = callback

    def set_finished_callback(self, callback: Callable[[], None]):
        """Set callback for when playback finishes."""
        self._on_playback_finished = callback

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def current_time(self) -> float:
        if self._audio_data is None:
            return 0.0
        if not self._is_playing:
            return self._playback_offset
        # Calculate position based on wall clock time (negative during
        # the lead-in silence: hold the cursor at the start)
        elapsed = max(0.0, time.time() - self._playback_started_at)
        pos = self._playback_offset + elapsed
        # Clamp to region bounds
        return min(pos, self._end_time)

    def _wait_for_thread(self):
        """Wait for the playback thread to finish."""
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def play(self, start_time: Optional[float] = None, end_time: Optional[float] = None):
        """
        Start playback.

        Args:
            start_time: Start time in seconds (None = current position)
            end_time: End time in seconds (None = end of file)
        """
        if self._audio_data is None:
            return

        self.stop()

        duration = self._audio_data.duration
        sr = self._audio_data.sample_rate

        if start_time is not None:
            self._start_time = max(0.0, min(start_time, duration))
        else:
            self._start_time = self._playback_offset

        if end_time is not None:
            self._end_time = max(self._start_time, min(end_time, duration))
        else:
            self._end_time = duration

        lead_in = (config['playback'].get('lead_in', 0.0)
                   if self.lead_in_enabled else 0.0)

        self._playback_offset = self._start_time
        # During a lead-in the clock starts only once the audio does,
        # so the cursor (and a pause) stays at the start meanwhile
        self._playback_started_at = float('inf') if lead_in > 0 else time.time()
        self._is_playing = True
        self._stop_event.clear()

        # Extract the region to play
        start_frame = int(self._start_time * sr)
        end_frame = int(self._end_time * sr)

        # Get audio data and convert to float32
        samples = self._audio_data.samples[start_frame:end_frame]
        if samples.ndim == 1:
            # Mono - duplicate to stereo for macOS compatibility
            samples = np.column_stack([samples, samples])
        # Apply playback gain and ensure contiguous float32 array
        if self._gain != 1.0:
            samples = samples * self._gain
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        # Pad with silence to prevent audio cutoff
        # (PortAudio can cut off the last few ms before the buffer fully plays out)
        silence_duration = config['playback']['silence_padding']
        if silence_duration > 0:
            silence_frames = int(silence_duration * sr)
            silence = np.zeros((silence_frames, samples.shape[1]), dtype=np.float32)
            samples = np.vstack([samples, silence])

        def wait_for_stream() -> bool:
            """Wait for the current sd.play() to end; True if stop requested."""
            while not self._stop_event.is_set():
                try:
                    stream = sd.get_stream()
                    if stream is None or not stream.active:
                        return False
                except Exception:
                    log.warning("Playback stream check failed", exc_info=True)
                    return False
                time.sleep(0.01)
            return True

        def playback_thread():
            ended = "finished"
            thread_started = time.time()
            try:
                if lead_in > 0:
                    log.debug("lead-in: %.3fs of silence", lead_in)
                    sd.play(np.zeros((int(lead_in * sr), samples.shape[1]),
                                     dtype=np.float32), sr)
                    if wait_for_stream():
                        ended = "stopped during lead-in"
                        return
                    self._playback_started_at = time.time()
                if log.isEnabledFor(logging.DEBUG):
                    log.debug("play %.3f-%.3fs: %d frames, %d ch, %d Hz, "
                              "gain %.2f -> %s (system default sink: %s)",
                              self._start_time, self._end_time,
                              samples.shape[0], samples.shape[1], sr,
                              self._gain, _describe_output_device(),
                              _describe_system_sink())
                sd.play(samples, sr)
                # Poll for completion or stop request instead of sd.wait()
                # so that sd.stop() is only ever called from this thread
                while not self._stop_event.is_set():
                    try:
                        stream = sd.get_stream()
                        if stream is None or not stream.active:
                            break
                    except Exception:
                        log.warning("Playback stream check failed",
                                    exc_info=True)
                        ended = "error"
                        break
                    time.sleep(0.01)
                else:
                    ended = "stopped"
            except Exception:
                log.warning("Audio playback failed (output device %s)",
                            _describe_output_device(), exc_info=True)
                ended = "error"
            finally:
                try:
                    sd.stop()
                except Exception:
                    log.warning("sd.stop() failed", exc_info=True)
                if log.isEnabledFor(logging.DEBUG):
                    try:
                        status = sd.get_status()
                    except Exception:
                        status = "?"
                    log.debug("playback %s after %.3fs (status: %s)", ended,
                              time.time() - thread_started,
                              status or "ok")
                with self._lock:
                    if self._is_playing:  # Only if not manually stopped
                        self._is_playing = False
                        self._playback_offset = self._end_time
                        if self._on_playback_finished:
                            self._on_playback_finished()

        self._thread = threading.Thread(target=playback_thread, daemon=True)
        self._thread.start()

    def pause(self):
        """Pause playback."""
        if self._is_playing:
            with self._lock:
                # Record current position before stopping
                self._playback_offset = self.current_time
                self._is_playing = False
            self._stop_event.set()
            self._wait_for_thread()

    def stop(self):
        """Stop playback and reset position."""
        with self._lock:
            self._is_playing = False
            self._playback_offset = self._start_time
        self._stop_event.set()
        self._wait_for_thread()

    def seek(self, time_pos: float):
        """Seek to a specific time."""
        if self._audio_data is None:
            return
        self._playback_offset = max(0.0, min(time_pos, self._audio_data.duration))

    def toggle_play_pause(self, start_time: Optional[float] = None,
                          end_time: Optional[float] = None):
        """Toggle between play and pause."""
        if self._is_playing:
            self.pause()
        else:
            self.play(start_time, end_time)
