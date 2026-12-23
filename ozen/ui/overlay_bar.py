"""The overlay controls in the main window's control panel.

``OverlayBar`` shows the *pinned* overlays (Pitch, Formants, Intensity) as
plain checkboxes and a "More (n)…" button that opens ``OverlayPicker`` —
every other overlay, grouped and searchable.  The extra overlays have no
axis of their own; the spectrogram draws a legend naming each one and the
range it is drawn over.

The list itself comes from the registry (``ozen/visualization/overlays.json``).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal, QPoint
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QScrollArea,
    QToolButton, QVBoxLayout, QWidget,
)

from ..visualization import overlays as registry


def _tooltip(spec, available: bool) -> str:
    tip = f"{spec.description}\nScale: {spec.range_text()}."
    if spec.needs_method:
        tip += f"\n\nNeeds Method: {spec.method_label} (full track, not points only)."
        if not available:
            tip += "\nUnavailable now; your choice is kept for when it is."
    return tip


class OverlayPicker(QFrame):
    """Popup listing every non-pinned overlay, grouped, with a filter box."""

    toggled = pyqtSignal(str, bool)

    def __init__(self, parent: QWidget, visible: dict[str, bool],
                 available: dict[str, bool]):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        self._filter = QLineEdit()
        self._filter.setPlaceholderText("Filter overlays…")
        self._filter.setClearButtonEnabled(True)
        self._filter.textChanged.connect(self._apply_filter)
        outer.addWidget(self._filter)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self._rows: list[tuple[QLabel, list[tuple[QCheckBox, str]]]] = []
        for group in registry.groups():
            specs = [s for s in registry.all_overlays()
                     if s.group == group and not s.pinned]
            if not specs:
                continue
            method_group = all(s.needs_method for s in specs)
            group_ok = any(available.get(s.key, True) for s in specs)
            if method_group and not group_ok:
                header = QLabel(f"<b>{group}</b> "
                                f"<span style='color: gray'>— needs Method: "
                                f"{specs[0].method_label}</span>")
            else:
                header = QLabel(f"<b>{group}</b>")
            lay.addWidget(header)
            boxes = []
            for spec in specs:
                cb = QCheckBox(spec.label)
                ok = available.get(spec.key, True)
                if ok:
                    r, g, b = spec.pen_color()
                    cb.setStyleSheet(
                        f"QCheckBox::indicator:checked {{ background: rgb({r},{g},{b}); "
                        f"border: 1px solid rgb({r},{g},{b}); }}")
                cb.setChecked(visible.get(spec.key, False))
                # Unavailable = disabled, checked or not: the choice is
                # kept and takes effect when its method is chosen again.
                cb.setEnabled(ok)
                cb.setToolTip(_tooltip(spec, ok))
                cb.toggled.connect(lambda v, k=spec.key: self.toggled.emit(k, v))
                lay.addWidget(cb)
                boxes.append((cb, f"{spec.label} {spec.group} {spec.description}".lower()))
            self._rows.append((header, boxes))
        lay.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(body.sizeHint().width() + 24)
        scroll.setMinimumHeight(min(body.sizeHint().height() + 8, 420))
        outer.addWidget(scroll)

    def _apply_filter(self, text: str):
        text = text.strip().lower()
        for header, boxes in self._rows:
            any_shown = False
            for cb, haystack in boxes:
                show = not text or text in haystack
                cb.setVisible(show)
                any_shown |= show
            header.setVisible(any_shown)

    def popup_below(self, anchor: QWidget):
        self.adjustSize()
        pos = anchor.mapToGlobal(QPoint(0, 0))
        screen = anchor.screen().availableGeometry()
        # Open upward when there is no room below (the bar sits at the
        # bottom of the window).
        y = pos.y() + anchor.height()
        if y + self.height() > screen.bottom():
            y = pos.y() - self.height()
        x = min(pos.x(), screen.right() - self.width())
        self.move(x, max(screen.top(), y))
        self.show()
        self._filter.setFocus()


class OverlayBar(QWidget):
    """Pinned checkboxes + "More…" + chips for the extra overlays shown."""

    visibility_changed = pyqtSignal(str, bool)

    def __init__(self, visible: dict[str, bool], parent: QWidget | None = None):
        super().__init__(parent)
        self._visible = {k: bool(visible.get(k, False)) for k in registry.keys()}
        self._available = {k: not registry.get(k).needs_method
                           for k in registry.keys()}

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self._checks: dict[str, QCheckBox] = {}
        for spec in registry.all_overlays():
            if not spec.pinned:
                continue
            cb = QCheckBox(spec.label)
            cb.setChecked(self._visible[spec.key])
            cb.setToolTip(_tooltip(spec, True))
            cb.toggled.connect(lambda v, k=spec.key: self.set_visible(k, v))
            lay.addWidget(cb)
            self._checks[spec.key] = cb

        self._more = QToolButton()
        self._more.setText("More…")
        self._more.setToolTip("Choose further overlays")
        self._more.clicked.connect(self._open_picker)
        lay.addWidget(self._more)

        lay.addStretch()
        self._update_more()

    # ── state ────────────────────────────────────────────────────────

    def visible(self) -> dict[str, bool]:
        return dict(self._visible)

    def visible_keys(self) -> list[str]:
        return [k for k, v in self._visible.items() if v]

    def set_visible(self, key: str, on: bool):
        on = bool(on)
        if self._visible.get(key) == on:
            return
        self._visible[key] = on
        cb = self._checks.get(key)
        if cb is not None and cb.isChecked() != on:
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._update_more()
        self.visibility_changed.emit(key, on)

    def set_available(self, available: dict[str, bool]):
        """Mark which overlays the current features can supply."""
        self._available.update(available)
        self._update_more()

    # ── widgets ──────────────────────────────────────────────────────

    def _open_picker(self):
        picker = OverlayPicker(self, self._visible, self._available)
        picker.toggled.connect(self.set_visible)
        picker.popup_below(self._more)

    def _update_more(self):
        extra = [registry.get(k) for k, v in self._visible.items()
                 if v and not registry.get(k).pinned]
        shown = [s for s in extra if self._available.get(s.key, True)]
        waiting = [s for s in extra if not self._available.get(s.key, True)]
        self._more.setText(f"More ({len(shown)})…" if shown else "More…")
        tip = "Choose further overlays"
        if shown:
            tip += "\n\nShown:\n" + "\n".join(f"• {s.label}" for s in shown)
        if waiting:
            tip += ("\n\nChosen but hidden:\n"
                    + "\n".join(f"• {s.label} (needs Method: {s.method_label})"
                                if s.needs_method else f"• {s.label}" for s in waiting))
        self._more.setToolTip(tip)
