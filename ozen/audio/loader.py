"""Audio file loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class AudioData:
    """Container for loaded audio data."""

    samples: np.ndarray  # Audio samples (mono or stereo)
    sample_rate: int
    duration: float  # Duration in seconds
    channels: int
    file_path: Path

    @property
    def times(self) -> np.ndarray:
        """Return time array for samples."""
        return np.arange(len(self.samples)) / self.sample_rate

    def get_mono(self) -> np.ndarray:
        """Return mono version of audio (average if stereo)."""
        if self.channels == 1:
            return self.samples
        return np.mean(self.samples, axis=1)

    def cut_range(self, start: float, end: float) -> np.ndarray:
        """Remove samples in [start, end) and return them as a float32 copy.

        The copy lets the caller park the slice on an undo stack without
        keeping a view into the (now-different) ``samples`` array alive.
        ``samples`` and ``duration`` are updated in place.
        """
        if end <= start:
            return np.zeros((0,) if self.samples.ndim == 1 else (0, self.channels),
                            dtype=np.float32)
        start = max(0.0, start)
        end = min(self.duration, end)
        i0 = int(round(start * self.sample_rate))
        i1 = int(round(end * self.sample_rate))
        if i1 <= i0:
            return np.zeros((0,) if self.samples.ndim == 1 else (0, self.channels),
                            dtype=np.float32)

        removed = self.samples[i0:i1].astype(np.float32, copy=True)
        self.samples = np.concatenate([self.samples[:i0], self.samples[i1:]])
        self.duration = len(self.samples) / self.sample_rate
        return removed

    def insert_samples(self, t: float, samples: np.ndarray) -> None:
        """Insert ``samples`` at time ``t``.

        Caller is responsible for sample-rate / channel-count compatibility
        — this method does not validate (the paste handler in main_window
        gives a better error message at the right place).  Casts to the
        existing dtype so downstream consumers don't see a sudden float32
        block in a float64 buffer.
        """
        if samples.size == 0:
            return
        t = max(0.0, min(self.duration, t))
        i = int(round(t * self.sample_rate))
        block = samples.astype(self.samples.dtype, copy=False)
        self.samples = np.concatenate([self.samples[:i], block, self.samples[i:]])
        self.duration = len(self.samples) / self.sample_rate


def load_audio(file_path: str | Path) -> AudioData:
    """
    Load an audio file and return AudioData.

    Supports formats: WAV, FLAC, OGG, etc. (via soundfile/libsndfile)
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    samples, sample_rate = sf.read(file_path, dtype='float64')

    # Handle mono vs stereo
    if samples.ndim == 1:
        channels = 1
    else:
        channels = samples.shape[1]

    duration = len(samples) / sample_rate

    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        duration=duration,
        channels=channels,
        file_path=file_path
    )
