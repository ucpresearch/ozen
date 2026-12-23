"""Plugins: extra formant methods, overlays, settings and menu items.

A plugin is an installed Python package with an entry point in the group
``ozen.plugins`` that names a function::

    [project.entry-points."ozen.plugins"]
    my_method = "my_package:register"

    def register(ozen):                       # an OzenPlugins, below
        ozen.add_formant_method(MyMethod())
        ozen.add_overlays(['My method'], [...], source='my_method')
        ozen.add_config('my_method', {'window_ms': 25})
        ozen.add_menu_action('Do something...', do_something)

``$OZEN_PLUGINS`` (``package:function``, comma-separated) adds plugins that
aren't installed, for development and tests;
``$OZEN_INSTALLED_PLUGINS=0`` leaves the installed ones out.  A plugin that fails to load is
reported and left out; Ozen runs without it.

Analysis runs in worker processes, which load the plugins themselves and
find a method by its ``id``.  So a method's settings, and what it returns,
must be picklable, and ``register`` must not create widgets.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from importlib import import_module, metadata
from typing import Any, Callable

ENTRY_POINT_GROUP = 'ozen.plugins'
FORMANTS = ('F1', 'F2', 'F3', 'F4')
BANDWIDTHS = ('B1', 'B2', 'B3', 'B4')


class FormantMethod:
    """A formant method offered in the Method menu beside Burg.

    Three kinds of values, all plain picklable data:

    * *prepared*: what :meth:`prepare` learned from the whole recording, once
      per file, and again when the options it depends on change ({} when it
      failed);
    * *options*: what the user chose in :meth:`edit_options` for this
      recording ({} = nothing);
    * *settings*: the two resolved into what :meth:`track` and
      :meth:`measure` need.
    """

    #: Stable id; also the ``source`` of the overlays this method supplies.
    id: str = ''
    #: Name in the Method menu.
    label: str = ''
    #: Tooltip line for the Method menu.
    description: str = ''
    #: Tooltip of the Options button; '' = the method has no options.
    options_tip: str = ''

    # ── in a worker process ──────────────────────────────────────────

    def prepare(self, audio_path: str, options: dict) -> dict:
        """Look at the whole recording once, before anything is measured."""
        return {}

    def track(self, audio_path: str, times, region: tuple[float, float],
              settings: dict) -> tuple[dict, dict]:
        """Formants over *region*, sampled at *times* (seconds in the file).

        Returns ``(values, extra)``: arrays as long as *times* for F1-F4 and
        B1-B4 (NaN or a missing key = no value), and any further per-frame
        fields, which overlays name as ``extra:<field>``.
        """
        raise NotImplementedError

    def measure(self, audio_path: str, intervals: list, display: dict,
                settings: dict) -> list[dict]:
        """Values at points inside labelled *intervals* ``(start, end, label)``.

        For the points-only display (see :meth:`edit_options`).  Each row has
        ``time`` and any of F1-F3 / B1-B3 / F0 / ``label`` / ``point``.
        """
        raise NotImplementedError

    # ── in the application ───────────────────────────────────────────

    def prepare_key(self, options: dict) -> tuple:
        """The part of *options* that :meth:`prepare` depends on: when it
        changes, the recording is prepared again."""
        return ()

    def options_label(self, prepared: dict, options: dict) -> str:
        """Text of the Options button, e.g. to show what is switched on."""
        return "Options…"

    def settings(self, prepared: dict, options: dict) -> dict:
        return dict(options)

    def key(self, settings: dict) -> tuple:
        """Hashable: equal keys mean interchangeable results."""
        return tuple(sorted((k, repr(v)) for k, v in settings.items()))

    def prepared_message(self, prepared: dict) -> tuple[str, int] | None:
        """Status-bar text (and its milliseconds) once prepared, or None."""
        return None

    def edit_options(self, host, options: dict,
                     display: dict | None) -> tuple[dict, dict | None] | None:
        """Show the options dialog.  Returns ``(options, display)``, or None
        when cancelled.

        *display* turns on the points-only display: Ozen draws
        :meth:`measure` on the intervals of the tier ``display['tier']``
        instead of the full track.  None = the full track.
        """
        return None


@dataclass(frozen=True)
class MenuAction:
    text: str
    run: Callable[[Any], None]    # called with a ui.plugin_host.PluginHost
    method_id: str | None = None


class OzenPlugins:
    """What a plugin's ``register`` function is given."""

    def __init__(self):
        self.methods: dict[str, FormantMethod] = {}
        self.actions: list[MenuAction] = []

    def add_formant_method(self, method: FormantMethod) -> None:
        if not method.id or not method.label:
            raise ValueError("a formant method needs an id and a label")
        if method.id in self.methods or method.id in ('burg', 'praatfan'):
            raise ValueError(f"formant method {method.id!r} already exists")
        self.methods[method.id] = method

    def add_overlays(self, groups: list[str], overlays: list[dict],
                     source: str) -> None:
        """Overlays in the format of ``visualization/overlays.json``."""
        from .visualization import overlays as registry
        method = self.methods.get(source)
        registry.register(groups, overlays, source, method.label if method else source)

    def add_config(self, section: str, defaults: dict) -> None:
        """Defaults for a section of the config file."""
        from .config import add_defaults
        add_defaults(section, defaults)

    def add_menu_action(self, text: str, run: Callable[[Any], None],
                        method_id: str | None = None) -> None:
        """An item in the File menu; *run* gets a ``PluginHost``."""
        self.actions.append(MenuAction(text, run, method_id))


_plugins: OzenPlugins | None = None


def _found() -> list[tuple[str, Callable]]:
    out = []
    if os.environ.get('OZEN_INSTALLED_PLUGINS') != '0':
        out = [(ep.name, ep.load) for ep in metadata.entry_points(group=ENTRY_POINT_GROUP)]
    for spec in filter(None, (s.strip() for s in os.environ.get('OZEN_PLUGINS', '').split(','))):
        def load(spec=spec):
            module, _, function = spec.partition(':')
            return getattr(import_module(module), function or 'register')
        out.append((spec, load))
    return out


def load_plugins() -> OzenPlugins:
    """Load every plugin, once per process."""
    global _plugins
    if _plugins is None:
        _plugins = OzenPlugins()
        done = set()
        for name, load in _found():
            try:
                register = load()
                if register not in done:
                    done.add(register)
                    register(_plugins)
            except Exception as e:
                print(f"Ozen plugin {name!r} was not loaded: {e}", file=sys.stderr)
    return _plugins


def formant_methods() -> list[FormantMethod]:
    return list(load_plugins().methods.values())


def get_method(method_id: str) -> FormantMethod:
    try:
        return load_plugins().methods[method_id]
    except KeyError:
        raise ValueError(f"no formant method {method_id!r}") from None


# ── worker-process entry points ──────────────────────────────────────

def measure_job(method_id: str, audio_path: str, intervals: list, display: dict,
                settings: dict) -> list[dict]:
    return get_method(method_id).measure(audio_path, intervals, display, settings) or []


def prepare_methods(audio_path: str, options: dict[str, dict] | None = None) -> dict[str, dict]:
    """``{method id: prepared}``; {} for a method that failed.

    *options*: what the user chose, by method id.
    """
    out = {}
    for method in formant_methods():
        try:
            out[method.id] = method.prepare(audio_path, (options or {}).get(method.id, {})) or {}
        except Exception as e:
            print(f"{method.label}: preparing the recording failed: {e}", file=sys.stderr)
            out[method.id] = {}
    return out
