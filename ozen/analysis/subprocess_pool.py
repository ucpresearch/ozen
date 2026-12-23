"""
Lazy-initialised, process-wide subprocess pool for heavy compute.

Both :mod:`feature_cache` (tile-by-tile feature extraction) and the
main window's spectrogram computation run their numerical work inside
this pool so the parent process's GIL stays free and the Qt event
loop can service pan/zoom / repaint events without blocking.

Why a shared pool (``max_workers=2``) rather than one pool per task?
----------------------------------------------------------------------
- A single warm pool amortises the ~2 s spawn cost across all callers.
- Two slots means a spectrogram recompute can run in parallel with a
  feature-tile extraction — important because after every pan-stop
  the UI needs *both* the new spec image and the new features for the
  region, and users perceive them arriving together as "smooth".
- Above two, returns diminish quickly and memory grows.

The pool uses the ``spawn`` context so worker processes start from
scratch and do not inherit Qt / praatfan / audio state from the
parent.  Cold-start is slower than fork, but spawn is Windows's only
mode and matches Linux/macOS behaviour byte-for-byte — one fewer
platform difference to debug.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


# Module-global singleton — lazy-initialised so importing this module
# doesn't eagerly spawn a subprocess (useful for headless tests).
_pool: ProcessPoolExecutor | None = None


def get_pool() -> ProcessPoolExecutor:
    """Return the shared pool, starting it on first use."""
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(
            max_workers=2, mp_context=mp.get_context('spawn'),
        )
    return _pool


def shutdown_pool() -> None:
    """Tear down the pool.  Safe to call multiple times.

    Called at app shutdown.  Drops queued futures AND terminates any
    running subprocess workers outright — the alternative is waiting
    for a possibly many-second extraction to finish,
    during which the dispatcher QThread is blocked in
    ``future.result()`` and the app can't exit cleanly.  Terminating
    causes the pending future to raise ``BrokenProcessPool``, which
    the dispatcher catches and ignores (signals have already been
    disconnected by the caller).
    """
    global _pool
    if _pool is not None:
        # ``_processes`` is a CPython implementation detail but is
        # the only way to force-kill running subprocess workers.
        # Guarded in case it changes.
        try:
            procs = list(getattr(_pool, '_processes', {}).values())
            for p in procs:
                try:
                    p.terminate()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            _pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        # Let the manager thread notice the dead workers and close the
        # queues (bounded, so closing never hangs), then collect the
        # pool: that unlinks its semaphores now.  Ozen leaves with
        # os._exit(), which skips the finalizers that would otherwise
        # do it, and resource_tracker then warns about "leaked
        # semaphore objects" at exit.
        try:
            thread = getattr(_pool, '_executor_manager_thread', None)
            if thread is not None:
                thread.join(timeout=2.0)
        except Exception:
            pass
        _pool = None
        gc.collect()
