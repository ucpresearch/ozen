"""The overlay registry: what can be drawn over the spectrogram.

Loaded from ``overlays.json`` beside this module — the one list the
spectrogram, the overlay picker, and the clipboard / point export all read,
and the file ozen-web can share so both front ends name, group and scale
the measurements the same way.  Plugins add their own (:func:`register`).

Most overlays have no axis of their own: a ``linear`` overlay maps a fixed
value range ``[lo, hi]`` onto the frequency axis bottom-to-top (as HNR and
NMR always have), an ``hz`` overlay is drawn at its value, and a
``log_pitch`` one shares the right-hand pitch axis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import config

_REGISTRY_PATH = Path(__file__).with_name('overlays.json')


@dataclass(frozen=True)
class OverlaySpec:
    key: str
    label: str
    group: str
    description: str
    source: str                    # 'praatfan', or a plugin formant method's id
    kind: str                      # 'curve' | 'curves' | 'pitch' | 'formants' | 'scatter'
    scale: str                     # 'hz' | 'linear' | 'log_pitch'
    fields: tuple[str, ...]
    columns: tuple[str, ...]
    color: tuple[int, int, int]
    color_key: str | None = None
    lo: float = 0.0
    hi: float = 1.0
    unit: str = ''
    dashed: bool = False
    pinned: bool = False
    default: bool = False
    decimals: int = 1
    # Frame flags, one per field: the drawn line breaks where the flag is
    # set (bandwidths a method marks as stuck at their limit).  Drawing only — the
    # hover box and Ctrl+C keep the values.
    gaps: tuple[str, ...] = ()
    # Shown beside F1-F4 in the hover box, under this short name, instead of
    # on a line of its own (columns end in F1, F2, ...).
    beside_formants: str = ''

    @property
    def needs_method(self) -> bool:
        """Only there under a plugin's formant method."""
        return self.source != 'praatfan'

    @property
    def method_label(self) -> str:
        return _source_labels.get(self.source, self.source)

    def pen_color(self) -> tuple[int, int, int]:
        """The config colour when one is set for this overlay, else the registry's."""
        if self.color_key:
            c = config.get('colors', {}).get(self.color_key)
            if c:
                return tuple(c[:3])
        return self.color

    def pen_width(self) -> float:
        if self.color_key:
            w = config.get('colors', {}).get(f'{self.color_key}_width')
            if w:
                return w
        return 2

    @staticmethod
    def _twin(field_name: str) -> str:
        """The ``extra:`` key holding the smoothed version of a field."""
        base = field_name[6:] if field_name.startswith('extra:') else field_name.split('.')[-1]
        return f'{base}_smooth'

    def is_smoothed(self, features) -> bool:
        """Whether *features* carries smoothed twins of every field.

        A plugin's formant method may supply an ``extra:<name>_smooth``
        twin of a field; when all fields have one, the overlay draws and
        exports those instead.
        """
        extra = getattr(features, 'extra', None) or {}
        return bool(self.fields) and all(self._twin(f) in extra for f in self.fields)

    def resolved(self, features) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """``(fields, columns)`` for *features* — the ``_smooth`` twins when present."""
        if self.is_smoothed(features):
            return (tuple('extra:' + self._twin(f) for f in self.fields),
                    tuple(c + '_smooth' for c in self.columns))
        return self.fields, self.columns

    def arrays(self, features) -> list[np.ndarray | None]:
        """This overlay's value arrays from *features* (``None`` = absent)."""
        return [_field(features, f) for f in self.resolved(features)[0]]

    def drawn(self, features) -> list[np.ndarray | None]:
        """:meth:`arrays` with NaN where a ``gaps`` flag is set.

        A missing flag array (Burg bandwidths, vowel-only mode) means no gaps.
        """
        arrays = self.arrays(features)
        if not self.gaps:
            return arrays
        out = []
        for arr, flag_name in zip(arrays, self.gaps):
            flag = _field(features, flag_name)
            if arr is not None and flag is not None and len(flag) == len(arr):
                arr = np.where(np.asarray(flag) > 0, np.nan, arr)
            out.append(arr)
        return out

    def available(self, features) -> bool:
        """Whether *features* carries this overlay's data."""
        if features is None:
            return not self.needs_method
        return all(a is not None for a in self.arrays(features))

    def to_screen(self, values: np.ndarray, f_start: float, f_end: float,
                  pitch_range: tuple[float, float] | None = None) -> np.ndarray:
        """Map *values* onto the frequency axis (NaN stays NaN)."""
        values = np.asarray(values, dtype=float)
        if self.scale == 'hz':
            return values
        span = f_end - f_start
        if self.scale == 'log_pitch':
            p_min, p_max = pitch_range or (50.0, 400.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                pos = (np.log(values) - np.log(p_min)) / (np.log(p_max) - np.log(p_min))
        else:
            pos = (values - self.lo) / (self.hi - self.lo)
        return np.clip(pos * span + f_start, f_start, f_end)

    def range_text(self) -> str:
        if self.scale == 'linear':
            return f"{self.lo:g} to {self.hi:g}{(' ' + self.unit) if self.unit else ''}, bottom to top"
        if self.scale == 'log_pitch':
            return "on the pitch axis"
        return "drawn at its frequency"


def _field(features, name: str):
    if features is None:
        return None
    if name.startswith('extra:'):
        return (getattr(features, 'extra', None) or {}).get(name[6:])
    if '.' in name:
        attr, sub = name.split('.', 1)
        return (getattr(features, attr, None) or {}).get(sub)
    return getattr(features, name, None)


def _spec(o: dict, source: str | None = None) -> OverlaySpec:
    fields = tuple(o['fields']) if 'fields' in o else (o['field'],)
    columns = tuple(o['columns']) if 'columns' in o else (o['column'],)
    gaps = tuple(o.get('gaps', ()))
    if len(fields) != len(columns) or (gaps and len(gaps) != len(fields)):
        raise ValueError(f"overlay {o['key']!r} needs one column (and gap flag) per field")
    return OverlaySpec(
        key=o['key'], label=o['label'], group=o['group'],
        description=o.get('description', ''),
        source=source or o.get('source', 'praatfan'),
        kind=o.get('kind', 'curve'), scale=o.get('scale', 'linear'),
        fields=fields, columns=columns, color=tuple(o.get('color', (128, 128, 128))),
        color_key=o.get('color_key'), lo=float(o.get('lo', 0.0)),
        hi=float(o.get('hi', 1.0)), unit=o.get('unit', ''),
        dashed=bool(o.get('dashed', False)), pinned=bool(o.get('pinned', False)),
        default=bool(o.get('default', False)), decimals=int(o.get('decimals', 1)),
        gaps=gaps, beside_formants=o.get('beside_formants', ''),
    )


_data = json.loads(_REGISTRY_PATH.read_text(encoding='utf-8'))
_groups: list[str] = list(_data['groups'])
_overlays: list[OverlaySpec] = [_spec(o) for o in _data['overlays']]
_source_labels: dict[str, str] = {}


def register(new_groups: list[str], overlays: list[dict], source: str,
             source_label: str) -> None:
    """Add a plugin's overlays (all or none); done before the window is built."""
    specs = [_spec(o, source) for o in overlays]
    all_keys = [s.key for s in _overlays + specs]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError(f"overlay keys used twice (source {source!r})")
    known = set(_groups) | set(new_groups)
    missing = [s.key for s in specs if s.group not in known]
    if missing:
        raise ValueError(f"overlays without a known group: {', '.join(missing)}")
    _groups.extend(g for g in new_groups if g not in _groups)
    _overlays.extend(specs)
    _source_labels[source] = source_label


def groups() -> tuple[str, ...]:
    return tuple(_groups)


def all_overlays() -> tuple[OverlaySpec, ...]:
    return tuple(_overlays)


def get(key: str) -> OverlaySpec:
    for s in all_overlays():
        if s.key == key:
            return s
    raise KeyError(key)


def keys() -> list[str]:
    return [s.key for s in all_overlays()]


def default_visible() -> dict[str, bool]:
    return {s.key: s.default for s in all_overlays()}


def extra_fields() -> list[str]:
    """The per-frame fields (``extra:*``) the overlays draw or read."""
    out = []
    for s in all_overlays():
        for f in s.fields + s.gaps:
            if f.startswith('extra:') and f[6:] not in out:
                out.append(f[6:])
    return out


def values_at(features, idx: int) -> dict[str, float]:
    """Every overlay value at frame *idx*, keyed by clipboard column name."""
    out: dict[str, float] = {}
    for s in all_overlays():
        for col, arr in zip(s.resolved(features)[1], s.arrays(features)):
            if arr is None or idx >= len(arr):
                continue
            v = arr[idx]
            if v is not None and np.isfinite(v):
                out[col] = round(float(v), s.decimals)
    return out


def columns_for(visible: dict[str, bool], features=None) -> list[str]:
    """Clipboard columns for the visible overlays, in registry order."""
    return [c for s in all_overlays() if visible.get(s.key)
            for c in (s.resolved(features)[1] if features is not None else s.columns)]
