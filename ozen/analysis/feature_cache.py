"""
Tile-based feature cache and persistent extraction worker.

The whole audio timeline is sliced into fixed-size tiles
(``tile_seconds`` wide, default 10 s).  Tile N covers
``[N * tile_seconds, (N+1) * tile_seconds)`` clamped to the file's
duration.  The cache is keyed by *(extraction parameters, tile index)*
so any pan/zoom that revisits a tile is instant, and a single
background worker (serialized, priority-queued) fills missing tiles —
prefetching one tile on each side of the visible range so panning in
either direction tends to hit warm cache.

Design notes
------------
- **No in-flight cancellation.**  Pure compute, no side effects;
  cancelling costs complexity for no benefit.  Stale results (for
  parameters that have since been invalidated) are simply not routed
  back to the UI on arrival.
- **Single worker thread.**  Two concurrent extractions
  would fight for the GIL and produce no net throughput; one-at-a-time
  with a priority queue is both simpler and faster.
- **Cache mutations on the Qt main thread.**  The worker only *reads*
  audio files and *emits* results; all cache insertions / invalidations
  happen in the main thread via queued signals, so no locking is
  needed.
"""

from __future__ import annotations

import queue
import traceback
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .acoustic import extract_features, AcousticFeatures
from .subprocess_pool import get_pool


# ── subprocess worker entry point ────────────────────────────────────

def _extract_tile_job(
    audio_path: str,
    tile_start: float,
    tile_end: float,
    extract_kwargs: dict,
) -> AcousticFeatures:
    """Run one tile's feature extraction inside a worker subprocess.

    Must be module-level (picklable) so ProcessPoolExecutor can
    dispatch it.  Imports are local so a spawn-context child only pulls
    in what it needs (avoiding Qt re-init in the child).
    """
    from .acoustic import extract_features as _extract
    return _extract(
        audio_path,
        start_time=tile_start,
        end_time=tile_end,
        **extract_kwargs,
    )


# Extraction fingerprint: a hashable tuple of everything that changes
# the computed feature values.  Equal keys → interchangeable results.
ParamsKey = tuple


def make_params_key(
    file_path: str,
    time_step: float,
    formant_method: str,
    preset: str,
    pitch_floor: float | None,
    pitch_ceiling: float | None,
    backend: str,
    method_key: tuple | None = None,
) -> ParamsKey:
    """Build a hashable fingerprint of an extraction configuration.

    ``file_path + mtime`` is included so editing the audio on disk
    implicitly invalidates the cache.  ``None`` values are preserved
    rather than coerced, so "auto (config default)" and an explicit
    value that *happens* to equal the default remain distinct — safer
    than silently merging them.

    *method_key* is a plugin formant method's fingerprint of its settings
    (``FormantMethod.key``), passed only when that method computes the
    tiles; Burg never reads any of it and would otherwise have its cache
    partitioned for nothing.
    """
    try:
        mtime = Path(file_path).stat().st_mtime
    except OSError:
        mtime = 0.0
    return (
        file_path, mtime, time_step, formant_method, preset,
        pitch_floor, pitch_ceiling, backend, method_key,
    )


class FeatureCache:
    """Per-params, per-tile store of :class:`AcousticFeatures`.

    All mutating methods must be called from the main (Qt) thread;
    :class:`FeatureWorker` only reads the audio file and emits results
    back for the main thread to :meth:`put`.
    """

    def __init__(self, tile_seconds: float = 10.0):
        self.tile_seconds = float(tile_seconds)
        self._cache: dict[ParamsKey, dict[int, AcousticFeatures]] = {}
        self._pending: set[tuple[ParamsKey, int]] = set()

    # ── tile geometry ────────────────────────────────────────────────

    def tile_indices(self, start: float, end: float) -> list[int]:
        """Tile indices whose time range intersects ``[start, end)``."""
        if end <= start:
            return []
        first = int(start // self.tile_seconds)
        # Half-open on the right — use a small epsilon to avoid picking
        # up the next tile when ``end`` lands exactly on a boundary.
        last = int((end - 1e-9) // self.tile_seconds)
        return list(range(max(0, first), max(0, last) + 1))

    def tile_range(self, idx: int, duration: float) -> tuple[float, float]:
        """``(tile_start, tile_end)`` clamped to the file's duration."""
        return (
            idx * self.tile_seconds,
            min((idx + 1) * self.tile_seconds, duration),
        )

    # ── presence checks ──────────────────────────────────────────────

    def has(self, params: ParamsKey, idx: int) -> bool:
        return idx in self._cache.get(params, {})

    def is_pending(self, params: ParamsKey, idx: int) -> bool:
        return (params, idx) in self._pending

    def missing(self, params: ParamsKey, indices: list[int]) -> list[int]:
        """Indices for which we have neither a cached result nor a
        pending extraction (i.e. worth enqueueing)."""
        return [i for i in indices
                if not self.has(params, i) and not self.is_pending(params, i)]

    # ── writes ───────────────────────────────────────────────────────

    def mark_pending(self, params: ParamsKey, idx: int) -> None:
        self._pending.add((params, idx))

    def put(
        self, params: ParamsKey, idx: int, features: AcousticFeatures,
    ) -> None:
        self._cache.setdefault(params, {})[idx] = features
        self._pending.discard((params, idx))

    def unmark_pending(self, params: ParamsKey, idx: int) -> None:
        self._pending.discard((params, idx))

    def invalidate_except(self, keep: ParamsKey | None) -> None:
        """Drop every params-entry whose key is not ``keep``.

        Called when the user changes extraction parameters: old cached
        results become invalid (they were computed under different
        settings), so we discard them.  In-flight requests for stale
        keys are also cleared from ``_pending``; their eventual
        completion is dropped on arrival.
        """
        if keep is None:
            self._cache.clear()
            self._pending.clear()
            return
        self._cache = {k: v for k, v in self._cache.items() if k == keep}
        self._pending = {(k, i) for (k, i) in self._pending if k == keep}

    # ── reads ────────────────────────────────────────────────────────

    def get(
        self, params: ParamsKey, idx: int,
    ) -> AcousticFeatures | None:
        return self._cache.get(params, {}).get(idx)

    def stitch(
        self, params: ParamsKey, indices: list[int],
    ) -> AcousticFeatures | None:
        """Concatenate tiles into a single contiguous :class:`AcousticFeatures`.

        Returns whatever we have from the supplied ``indices`` in order;
        missing tiles are silently skipped so the caller sees partial
        results instead of nothing during extraction.  Returns ``None``
        only if no tile is cached at all.

        Always allocates fresh arrays (even for the single-tile case)
        — callers routinely mutate the returned object in place
        (e.g. the vowel-only overlay blanks formants before writing
        sparse rows), and mutating a cached tile's arrays would
        corrupt the cache for subsequent reads.
        """
        tiles = [self.get(params, i) for i in indices]
        tiles = [t for t in tiles if t is not None]
        if not tiles:
            return None
        # _concat_features uses np.concatenate, which always returns a
        # new array — safe to mutate even when ``len(tiles) == 1``.
        return _concat_features(tiles)


def _concat_features(
    tiles: list[AcousticFeatures],
) -> AcousticFeatures:
    """Concatenate the per-frame arrays of consecutive tiles.

    Assumes the caller passed tiles in time order.  Gaps (if any) are
    not filled — the resulting ``times`` array simply jumps over
    missing tile ranges, which is fine for scatter/line overlays that
    already render NaN as breaks.
    """
    def cat(attr: str) -> np.ndarray:
        return np.concatenate([getattr(t, attr) for t in tiles])

    formants = {
        k: np.concatenate([t.formants[k] for t in tiles])
        for k in ('F1', 'F2', 'F3', 'F4')
    }
    bandwidths = {
        k: np.concatenate([t.bandwidths[k] for t in tiles])
        for k in ('B1', 'B2', 'B3', 'B4')
    }
    return AcousticFeatures(
        times=cat('times'),
        f0=cat('f0'),
        intensity=cat('intensity'),
        hnr=cat('hnr'),
        formants=formants,
        bandwidths=bandwidths,
        cog=cat('cog'),
        spectral_std=cat('spectral_std'),
        skewness=cat('skewness'),
        kurtosis=cat('kurtosis'),
        nasal_murmur_ratio=cat('nasal_murmur_ratio'),
        spectral_tilt=cat('spectral_tilt'),
        nasal_ratio=cat('nasal_ratio'),
        extra=_concat_extra(tiles),
    )


def _concat_extra(tiles: list[AcousticFeatures]) -> dict[str, np.ndarray]:
    """Concatenate the methods' extra fields; a tile without a field gets NaN."""
    names = []
    for t in tiles:
        for k in (getattr(t, 'extra', None) or {}):
            if k not in names:
                names.append(k)
    return {
        k: np.concatenate([
            (t.extra.get(k) if k in (t.extra or {})
             else np.full(len(t.times), np.nan))
            for t in tiles
        ])
        for k in names
    }


# ── worker ───────────────────────────────────────────────────────────


# Sentinel item used to wake the worker from .get() on shutdown.
_STOP_SENTINEL = object()


class FeatureWorker(QThread):
    """Dispatcher thread that runs tile extraction in a subprocess.

    The actual ``extract_features`` call happens in a persistent
    :class:`~concurrent.futures.ProcessPoolExecutor` (single worker,
    ``spawn`` context) so the main Python process keeps its GIL fully
    free — panning / zooming stays responsive even when extract is
    busy.  This :class:`QThread` just pulls jobs from a priority queue,
    dispatches them to the pool, waits for each future, and emits the
    result back on the Qt main thread via signals.

    The spawn context is important: a forked child would inherit the
    parent's Qt event loop, open audio handles, and praatfan backend
    state, which risks deadlocks or double-initialisation.  Spawn pays
    a ~1 s cold-start tax on the first tile; subsequent tiles reuse
    the warm worker.
    """

    tile_ready = pyqtSignal(object, int, object)   # params_key, idx, features
    tile_error = pyqtSignal(object, int, str)      # params_key, idx, message

    def __init__(self):
        super().__init__()
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        # Monotonic counter so items with identical priority are pulled
        # in FIFO order (PriorityQueue tiebreaks by the next tuple
        # element, so we include it explicitly).
        self._seq = 0
        self._stopped = False
        # Shared process pool — see ``subprocess_pool.py`` for the
        # rationale (one warm pool, two workers).
        self._pool = get_pool()

    def enqueue(
        self,
        priority: int,
        params: ParamsKey,
        idx: int,
        audio_path: str,
        tile_start: float,
        tile_end: float,
        extract_kwargs: dict,
    ) -> None:
        self._seq += 1
        self._queue.put((
            priority, self._seq, params, idx,
            audio_path, tile_start, tile_end, extract_kwargs,
        ))

    def stop(self) -> None:
        """Signal the dispatcher to exit and tear down the subprocess.

        Call from the main thread at shutdown.  Safe to call multiple
        times.  Any in-flight tile finishes before the pool is closed;
        queued-but-unstarted tiles are dropped.
        """
        self._stopped = True
        # Highest-priority sentinel so it's picked up immediately.
        self._queue.put((-1, 0, _STOP_SENTINEL, -1, '', 0.0, 0.0, {}))
        # Shutdown is non-blocking; the dispatcher's run() loop will
        # break out and the pool will be torn down in the finally clause.

    def run(self) -> None:
        # Pool lifecycle is managed by ``subprocess_pool.shutdown_pool``
        # (called from MainWindow.closeEvent).  We don't tear it down
        # here because the spectrogram compute path shares it.
        while not self._stopped:
            try:
                (priority, seq, params, idx,
                 path, tstart, tend, kwargs) = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if params is _STOP_SENTINEL or self._stopped:
                return
            try:
                future: Future = self._pool.submit(
                    _extract_tile_job, path, tstart, tend, kwargs,
                )
                features = future.result()
                self.tile_ready.emit(params, idx, features)
            except Exception as e:
                self.tile_error.emit(
                    params, idx, f"{e}\n{traceback.format_exc()}",
                )
