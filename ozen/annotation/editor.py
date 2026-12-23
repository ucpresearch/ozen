"""
Annotation editor widget for displaying and editing annotation tiers.

This module provides the visual interface for creating and editing
annotation tiers (similar to Praat's TextGrid editor). It consists of:

    TierItem: A pyqtgraph GraphicsObject that renders a single tier
        as a horizontal band with interval boundaries and labels.

    AnnotationEditorWidget: A pyqtgraph GraphicsLayoutWidget that manages
        multiple TierItem objects and handles user interaction.

Features:
    - Visual display of interval tiers with labels and durations
    - Click to select intervals, double-click to add boundaries
    - Drag boundaries to move them (with "Move linked boundaries", the
      boundaries of the other tiers at the same time move along)
    - Inline text editing for interval labels
    - Play buttons for individual intervals
    - Keyboard shortcuts (Enter to add boundary, Delete to remove)
    - Undo support for boundary and text changes
    - Synchronized cursor with waveform/spectrogram views

Architecture:
    The editor inherits from pg.GraphicsLayoutWidget and uses custom
    GraphicsObjects (TierItem) for rendering. This allows efficient
    zooming/panning while maintaining crisp text rendering. Mouse events
    are handled at the widget level and dispatched to appropriate tier items.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal, Qt, QRectF, QPointF, QLineF, QEvent
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPolygonF, QTransform
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLineEdit, QMenu, QToolTip

from .tier import Tier, Interval, AnnotationSet
from ..config import config
from ..review import boundaries as rb
from ..mzd.edit import Move, is_fixed_boundary, structural_links


class TierItem(pg.GraphicsObject):
    """
    A single annotation tier displayed as horizontal band with intervals.

    This GraphicsObject renders one tier of annotations, including:
    - Background color for the tier band
    - Vertical lines for interval boundaries
    - Text labels for each interval
    - Duration display for each interval
    - Play buttons for selected intervals
    - Visual highlighting for selected intervals and hovered boundaries

    The paint() method is optimized to only render intervals that are
    currently visible in the view, enabling smooth performance with
    many intervals.
    """

    # Tier height in pixels (approximately)
    TIER_HEIGHT = 60
    # Play button size
    PLAY_BUTTON_HEIGHT = 0.18  # fraction of tier height (Y axis)
    PLAY_BUTTON_WIDTH = 0.008  # width in seconds (X axis) - about 8ms

    def __init__(self, tier: Tier, y_pos: float, height: float, parent=None):
        super().__init__(parent)
        self.tier = tier
        self._y_pos = y_pos
        self._height = height
        # ``_selected_range`` is the source of truth — ``(first, last)``
        # interval indices, inclusive.  Single selection is represented
        # as ``(idx, idx)``.  ``_selected_interval`` is kept as a derived
        # convenience for callers that only care about single selection
        # (returns the first index, or None for no selection).
        self._selected_range: tuple[int, int] | None = None
        self._hovered_boundary: int | None = None
        self._hovered_play_button: int | None = None  # interval index of hovered play button

        # Colors
        self._bg_color = QColor(240, 240, 240)
        self._border_color = QColor(100, 100, 100)
        self._boundary_color = QColor(0, 100, 200)
        self._selected_color = QColor(200, 220, 255)
        self._text_color = QColor(0, 0, 0)
        self._label_bg_color = QColor(255, 255, 255, 200)
        self._play_button_color = QColor(0, 120, 0, 230)  # Dark green for play button
        self._play_button_hover_color = QColor(0, 180, 0, 255)  # Brighter on hover
        self._play_button_border_color = QColor(0, 80, 0, 255)  # Border color

        # Text items for interval labels (managed separately)
        self._text_items: list[pg.TextItem] = []
        # Text items for interval durations
        self._duration_items: list[pg.TextItem] = []
        # Text item for tier name
        self._name_item: pg.TextItem | None = None

    def boundingRect(self) -> QRectF:
        """Return the bounding rectangle of this tier."""
        # Use a very wide range for X since we don't know the time extent
        return QRectF(0, self._y_pos, 100000, self._height)

    def paint(self, painter: QPainter, option, widget=None):
        """Draw the tier with intervals and boundaries."""
        if self.tier is None:
            return

        import bisect

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Get the view's visible range
        view = self.getViewBox()
        if view is None:
            return

        view_range = view.viewRange()
        x_min, x_max = view_range[0]

        # Draw background
        rect = QRectF(x_min, self._y_pos, x_max - x_min, self._height)
        painter.fillRect(rect, self._bg_color)

        # Draw selected interval(s) highlight.  The range is inclusive
        # so a single-interval selection is ``(idx, idx)``.  Play button
        # only renders on the first interval of the range and plays
        # the whole span when clicked.
        if self._selected_range is not None:
            all_times = self.tier.get_all_times()
            first, last = self._selected_range
            n_intervals = len(all_times) - 1
            first = max(0, min(n_intervals - 1, first))
            last = max(first, min(n_intervals - 1, last))

            range_start = all_times[first]
            range_end = all_times[last + 1]
            if range_end > x_min and range_start < x_max:
                int_rect = QRectF(range_start, self._y_pos,
                                  range_end - range_start, self._height)
                painter.fillRect(int_rect, self._selected_color)

                # Play button on the first interval — plays the
                # entire range via interval_play_requested(start, end).
                iv_start = range_start
                iv_end = all_times[first + 1]
                view_width = x_max - x_min
                btn_width = max(0.005, min(0.025, view_width * 0.01))
                btn_height = self._height * self.PLAY_BUTTON_HEIGHT
                btn_margin_y = btn_height * 0.2
                btn_margin_x = btn_width * 0.8
                btn_left = iv_start + btn_margin_x
                btn_bottom = self._y_pos + btn_margin_y
                btn_top = btn_bottom + btn_height

                if iv_end - iv_start > btn_width * 2:
                    triangle = QPolygonF([
                        QPointF(btn_left, btn_top),
                        QPointF(btn_left, btn_bottom),
                        QPointF(btn_left + btn_width, btn_bottom + btn_height / 2),
                    ])
                    if first == self._hovered_play_button:
                        painter.setBrush(self._play_button_hover_color)
                    else:
                        painter.setBrush(self._play_button_color)
                    painter.setPen(pg.mkPen(color=self._play_button_border_color, width=1))
                    painter.drawPolygon(triangle)

        # Draw boundaries using binary search to find only visible ones
        painter.setBrush(Qt.BrushStyle.NoBrush)
        boundaries = self.tier._boundaries  # Direct access avoids .copy()
        first_b = bisect.bisect_left(boundaries, x_min)
        last_b = bisect.bisect_right(boundaries, x_max)

        doc_tier = self.tier.mzd
        for i in range(first_b, last_b):
            boundary = boundaries[i]
            if doc_tier is not None and is_fixed_boundary(doc_tier, i + 1):
                # .mzd: an utterance's or word's edge shown on a lower tier (not movable here)
                painter.setPen(pg.mkPen(color=(120, 120, 120), width=1, style=Qt.PenStyle.DashLine))
            elif i == self._hovered_boundary:
                painter.setPen(pg.mkPen(color=(255, 100, 0), width=3))
            else:
                painter.setPen(pg.mkPen(color=self._boundary_color, width=2))
            painter.drawLine(
                QPointF(boundary, self._y_pos),
                QPointF(boundary, self._y_pos + self._height)
            )

        # Draw tier border
        painter.setPen(pg.mkPen(color=self._border_color, width=1))
        painter.drawRect(rect)

        # .mzd phones tier: deleted phones, where they would be
        if doc_tier is not None and getattr(doc_tier, 'marks', None):
            self._paint_marks(painter, x_min, x_max)

        # Tier name and interval labels are drawn using TextItems (see update_text_items)

    # ── .mzd: deleted phones drawn as small marks at the top of the tier ──

    MARK_FONT = QFont("Arial", 8)

    def mark_boxes(self, tr: QTransform, x_min: float | None = None,
                   x_max: float | None = None) -> list[tuple]:
        """The deleted-phone marks of a .mzd phones tier and their boxes in
        device pixels (``tr``: this item's coordinates to the device's):
        [(Mark, QRectF)].  A plain mark is centred on its time; a fused one
        sits beside the realiser's edge, on the slot's side, touching it."""
        doc_tier = self.tier.mzd if self.tier is not None else None
        marks = getattr(doc_tier, 'marks', None) or []
        if not marks:
            return []
        fm = QFontMetricsF(self.MARK_FONT)
        h = fm.height() + 2
        out = []
        for m in marks:
            if x_min is not None and not (x_min <= m.time <= x_max):
                continue
            top = tr.map(QPointF(m.time, self._y_pos + self._height))
            bottom = tr.map(QPointF(m.time, self._y_pos))
            y = min(top.y(), bottom.y()) + 2
            w = fm.horizontalAdvance(m.label) + 6
            x = top.x()
            left = x - w if m.fused == 'next' else x if m.fused == 'prev' else x - w / 2
            out.append((m, QRectF(left, y, w, h)))
        return out

    def _paint_marks(self, painter: QPainter, x_min: float, x_max: float):
        boxes = self.mark_boxes(painter.transform(), x_min, x_max)
        if not boxes:
            return
        painter.save()
        painter.resetTransform()
        painter.setFont(self.MARK_FONT)
        faint = QColor(110, 110, 110)
        dark = QColor(30, 30, 30)
        for m, r in boxes:
            painter.setOpacity(0.85)
            painter.fillRect(r, QColor(255, 255, 255))
            painter.setOpacity(1.0)
            if m.fused is None:
                painter.setPen(pg.mkPen(color=faint, width=1, style=Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(r, 3, 3)
                painter.setPen(faint)
            else:
                # solid, open on the realiser's side (joined to it)
                painter.setPen(pg.mkPen(color=faint, width=1))
                l, t, rr, b = r.left(), r.top(), r.right(), r.bottom()
                if m.fused == 'next':
                    lines = [QLineF(rr, t, l, t), QLineF(l, t, l, b), QLineF(l, b, rr, b)]
                else:
                    lines = [QLineF(l, t, rr, t), QLineF(rr, t, rr, b), QLineF(rr, b, l, b)]
                for ln in lines:
                    painter.drawLine(ln)
                painter.setPen(dark)
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, m.label)
        painter.restore()

    @property
    def _selected_interval(self) -> int | None:
        """Backwards-compat: first index of the range, or None."""
        return self._selected_range[0] if self._selected_range else None

    def set_selected_interval(self, index: int | None):
        """Set a single-interval selection."""
        if index is None:
            self._selected_range = None
        else:
            self._selected_range = (index, index)
        self.update()

    def set_selected_range(self, first: int | None, last: int | None):
        """Set a contiguous interval-range selection (inclusive).

        Pass ``None``, ``None`` to clear.  The range is normalised
        so ``first <= last``.
        """
        if first is None or last is None:
            self._selected_range = None
        else:
            lo, hi = (first, last) if first <= last else (last, first)
            self._selected_range = (lo, hi)
        self.update()

    def get_selected_range_times(self) -> tuple[float, float] | None:
        """Return ``(start_time, end_time)`` covering the selected range.

        Returns ``None`` if nothing is selected or the range is stale
        (intervals were removed beneath us).
        """
        if self._selected_range is None or self.tier is None:
            return None
        all_times = self.tier.get_all_times()
        n_intervals = len(all_times) - 1
        first, last = self._selected_range
        if first < 0 or last >= n_intervals:
            return None
        return (all_times[first], all_times[last + 1])

    def set_hovered_boundary(self, index: int | None):
        """Set the hovered boundary for highlighting."""
        self._hovered_boundary = index
        self.update()

    def set_hovered_play_button(self, index: int | None):
        """Set the hovered play button for highlighting."""
        self._hovered_play_button = index
        self.update()

    def get_play_button_at(self, x: float, y: float, view_range: tuple[float, float] = None) -> int | None:
        """Check if the point (x, y) is over a play button. Returns interval index or None.

        Play button only exists for the selected interval.
        """
        if self.tier is None or self._selected_interval is None:
            return None

        intervals = self.tier.get_intervals()
        if self._selected_interval >= len(intervals):
            return None

        interval = intervals[self._selected_interval]

        # Calculate adaptive button width based on view range
        if view_range:
            view_width = view_range[1] - view_range[0]
            btn_width = max(0.005, min(0.025, view_width * 0.01))
        else:
            btn_width = self.PLAY_BUTTON_WIDTH

        btn_height = self._height * self.PLAY_BUTTON_HEIGHT
        btn_margin_y = btn_height * 0.2
        btn_margin_x = btn_width * 0.8  # Must match paint() method

        # Skip if interval too narrow
        if interval.end - interval.start <= btn_width * 2:
            return None

        btn_left = interval.start + btn_margin_x
        btn_right = btn_left + btn_width
        btn_bottom = self._y_pos + btn_margin_y
        btn_top = btn_bottom + btn_height

        if btn_left <= x <= btn_right and btn_bottom <= y <= btn_top:
            return self._selected_interval

        return None

    # Maximum number of text items per tier to avoid performance issues
    # with large TextGrids (e.g. 3000+ phone intervals).  At full zoom,
    # labels are unreadable anyway, so we skip them.
    MAX_TEXT_ITEMS = 200

    def update_text_items(self, plot_widget, view_range=None):
        """Update text items for interval labels, durations, and tier name.

        Only creates text items for intervals visible in the current view,
        using binary search on boundaries to avoid iterating all intervals.
        Skips labels entirely when too many intervals are visible (unreadable
        at that zoom level).
        """
        import bisect

        # Remove old text items
        for item in self._text_items:
            plot_widget.removeItem(item)
        self._text_items.clear()

        for item in self._duration_items:
            plot_widget.removeItem(item)
        self._duration_items.clear()

        if self._name_item is not None:
            plot_widget.removeItem(self._name_item)
            self._name_item = None

        # Determine visible range
        if view_range is not None:
            x_min = view_range[0]
            x_max = view_range[1]
        else:
            x_min = 0
            x_max = 1000

        # Create tier name label at the left edge of visible area
        name_item = pg.TextItem(
            text=self.tier.name,
            color=(0, 0, 0),
            anchor=(0, 0.5),  # Left-center anchor
            fill=pg.mkBrush(255, 255, 255, 200)  # White background
        )
        name_item.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        name_item.setPos(x_min + 0.01, self._y_pos + self._height - 10)
        plot_widget.addItem(name_item)
        self._name_item = name_item

        # Use binary search to find only the visible interval range.
        # all_times = [start, b0, b1, ..., bn, end]
        all_times = self.tier.get_all_times()
        first_idx = max(0, bisect.bisect_right(all_times, x_min) - 1)
        last_idx = min(len(all_times) - 1, bisect.bisect_left(all_times, x_max))
        n_visible = last_idx - first_idx

        # Skip text items when too many intervals are visible (unreadable)
        if n_visible > self.MAX_TEXT_ITEMS:
            return

        for i in range(first_idx, last_idx):
            if i >= len(all_times) - 1:
                break
            iv_start = all_times[i]
            iv_end = all_times[i + 1]
            label = self.tier._labels[i] if i < len(self.tier._labels) else ""

            center_x = (iv_start + iv_end) / 2

            # Interval label (center)
            if label:
                center_y = self._y_pos + self._height / 2
                text_item = pg.TextItem(
                    text=label,
                    color=(0, 0, 0),
                    anchor=(0.5, 0.5)  # Center anchor
                )
                text_item.setPos(center_x, center_y)
                plot_widget.addItem(text_item)
                self._text_items.append(text_item)

            # Duration label (bottom) - small gray text
            duration = iv_end - iv_start
            if duration >= 0.01:  # Only show if >= 10ms
                duration_text = f"{duration*1000:.0f}ms" if duration < 1 else f"{duration:.2f}s"
                duration_item = pg.TextItem(
                    text=duration_text,
                    color=(120, 120, 120),  # Gray
                    anchor=(0.5, 1.0)  # Bottom-center anchor
                )
                duration_item.setFont(QFont("Arial", 7))
                duration_item.setPos(center_x, self._y_pos + 8)
                plot_widget.addItem(duration_item)
                self._duration_items.append(duration_item)


class AnnotationEditorWidget(pg.GraphicsLayoutWidget):
    """Widget for displaying and editing annotation tiers."""

    # Signals
    time_range_changed = pyqtSignal(float, float)  # (start, end)
    cursor_moved = pyqtSignal(float)  # time position
    selection_changed = pyqtSignal(float, float)  # (start, end)
    selection_clicked = pyqtSignal()  # emitted when user clicks inside selection

    # Annotation-specific signals
    boundary_added = pyqtSignal(int, float)  # (tier_index, time)
    boundary_removed = pyqtSignal(int, int)  # (tier_index, boundary_index)
    boundary_moved = pyqtSignal(int, int, float)  # (tier_index, boundary_index, new_time) - every step
    # Every applied (linked) move: (names of the tiers moved, from time, to time)
    boundaries_moved = pyqtSignal(list, float, float)
    # A drag (or a key move) finished and moved something: one undo step
    boundary_move_committed = pyqtSignal()
    interval_text_changed = pyqtSignal(int, int, str)  # (tier_index, interval_index, text) - per character
    text_edit_finished = pyqtSignal(int, int)  # (tier_index, interval_index) - when edit session ends
    interval_selected = pyqtSignal(int, int)  # (tier_index, interval_index)
    interval_play_requested = pyqtSignal(float, float)  # (start, end)

    # Constants
    TIER_HEIGHT = 60  # pixels per tier

    def __init__(self, parent=None):
        super().__init__(parent)
        self._plot = None  # Will be created in _setup_plot

        self._annotations: AnnotationSet | None = None
        self._duration: float = 0.0
        self._cursor_time: float = 0.0
        self._selection_start: float | None = None
        self._selection_end: float | None = None
        self._is_dragging: bool = False
        self._dragging_boundary: tuple[int, int] | None = None  # (tier_idx, boundary_idx)
        # The boundaries a drag moves (REVIEW_SPEC §10 refs), fixed when it
        # starts, and where they were then (for the undo step)
        self._drag_links: list[rb.BoundaryRef] | None = None
        self._drag_from: float | None = None
        #: Move linked boundaries: a drag also moves the other tiers'
        #: boundaries within 1 ms (MainWindow persists the choice)
        self.link_boundaries: bool = True
        #: While a .mzd document is open (``ozen.mzd.document.DocEditor``,
        #: set by MainWindow): the tiers are drawn from it, and every edit
        #: goes to it as the core's edit (it may refuse, with a message)
        self.doc_editor = None
        self._click_start_pos: float | None = None

        # Selected interval for editing.  ``_selected_interval_idx``
        # is the *extent* of the selection; ``_anchor_interval_idx``
        # is the shift-click anchor.  Single-click sets both to the
        # same index; shift-click (or Shift+Left/Right) moves only
        # the extent, producing a contiguous range from
        # ``min(anchor, extent)`` to ``max(anchor, extent)``.
        self._selected_tier_idx: int | None = None
        self._selected_interval_idx: int | None = None
        self._anchor_interval_idx: int | None = None

        # Currently hovered tier and boundary (for keyboard operations like Delete)
        self._hovered_tier_idx: int | None = None
        self._hovered_boundary_idx: int | None = None

        self._tier_items: list[TierItem] = []

        self._setup_plot()
        self._setup_cursor()
        self._setup_selection()
        self._setup_text_editor()

        # Enable mouse tracking for hover cursor
        self.setMouseTracking(True)

        # Enable keyboard focus for text input
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Flag to prevent Enter from adding boundary after text editor closes
        self._ignore_next_enter = False

        # Undo stack: list of (action_type, tier_idx, data) tuples
        # action_type: 'add_boundary', 'remove_boundary', 'set_text',
        # 'move_boundaries' (data = (refs, from_time, to_time))
        self._undo_stack: list[tuple] = []
        self._max_undo = 100  # Maximum number of undo steps
        # Undone actions, last undone on top: redo() re-applies them.  The
        # entries carry what redo needs: 'set_text' (interval_idx, old, new),
        # 'mzd' (doc_before, move, doc_after); the others as on the undo stack
        self._redo_stack: list[tuple] = []

        # Track original text when editing starts (for undo)
        self._text_edit_original: str | None = None
        self._text_edit_tier_idx: int | None = None
        self._text_edit_interval_idx: int | None = None

    def _setup_text_editor(self):
        """Setup inline text editor for interval labels.

        The QLineEdit is restyled and resized to *fuse* with the selected
        interval — same fill colour, no border, centred text, matching
        fonts — so editing feels inline (Praat-style) rather than via a
        floating popup.  All editing semantics (caret, arrow nav, paste,
        IME, selection) are inherited from QLineEdit unchanged.
        """
        self._text_editor = QLineEdit(self)
        # Match TierItem._selected_color so the editor visually *is* the
        # interval's selection fill.
        self._text_editor.setStyleSheet(
            "QLineEdit {"
            " background-color: rgb(200, 220, 255);"
            " border: none;"
            " padding: 0px;"
            " color: black;"
            "}"
        )
        self._text_editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text_editor.hide()
        self._text_editor.returnPressed.connect(self._on_text_editor_enter)
        self._text_editor.textChanged.connect(self._on_text_editor_changed)
        # Finalize edit when focus is lost (clicking elsewhere)
        self._text_editor.installEventFilter(self)

    def _setup_plot(self):
        """Configure the plot appearance."""
        self.setBackground('w')

        # Create the plot inside the layout (like SpectrogramWidget)
        self._plot = self.addPlot(row=0, col=0)
        self._plot.showGrid(x=True, y=False, alpha=0.2)
        self._plot.setLabel('bottom', 'Time', units='s')

        # Hide Y axis labels (tiers are labeled internally)
        self._plot.getAxis('left').setWidth(70)
        self._plot.getAxis('left').setStyle(showValues=False)
        self._plot.getAxis('left').setTicks([])
        self._plot.setLabel('left', '')  # Clear any left axis label

        # Add right axis placeholder for alignment
        self._plot.showAxis('right')
        self._plot.getAxis('right').setWidth(70)
        self._plot.getAxis('right').setStyle(showValues=False)
        self._plot.getAxis('right').setTicks([])

        # Disable default mouse handling
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.vb.setDefaultPadding(0)

        # Disable pyqtgraph's menu and keyboard handling so we can handle text input
        self._plot.setMenuEnabled(False)
        self._plot.vb.setMenuEnabled(False)
        # Disable ViewBox keyboard shortcuts (like 'a' for autorange)
        self._plot.vb.state['enableMenu'] = False
        # Hide the autorange "A" button
        self._plot.hideButtons()

        # Connect view range changes
        self._plot.sigXRangeChanged.connect(self._on_x_range_changed)

    def _setup_cursor(self):
        """Setup the playback cursor line."""
        self._cursor_line = pg.InfiniteLine(
            pos=0,
            angle=90,
            pen=pg.mkPen(color=(200, 0, 0), width=2),
            movable=False
        )
        self._cursor_line.setZValue(1000)  # Ensure cursor is always on top
        self._plot.addItem(self._cursor_line)

    def _setup_selection(self):
        """Setup the selection region."""
        self._selection_region = pg.LinearRegionItem(
            values=[0, 0],
            brush=pg.mkBrush(180, 180, 255, 80),
            pen=pg.mkPen(color=(80, 80, 180), width=1),
            movable=True
        )
        self._selection_region.hide()
        self._selection_region.sigRegionChanged.connect(self._on_selection_changed)
        self._plot.addItem(self._selection_region)

    def set_annotations(self, annotations: AnnotationSet):
        """Set the annotation set to display."""
        # Drop the old set's selection and inline edit without committing:
        # its indices would point into the new set, and the next keystroke
        # would edit (and dirty) an interval of the new file.
        self._text_edit_original = None
        self._text_edit_tier_idx = None
        self._text_edit_interval_idx = None
        self._text_editor.hide()
        self._clear_interval_selection()
        self._annotations = annotations
        self._duration = annotations.duration
        self._rebuild_tier_items()
        self._update_y_range()
        # Only reset X range to full duration if no view is set yet
        # (preserves the current zoom when loading a TextGrid mid-session)
        current_range = self._plot.viewRange()[0]
        if self._duration > 0 and (current_range[1] - current_range[0]) <= 0:
            self._plot.setXRange(0, self._duration, padding=0)
        # Initial refresh to render tier labels
        self.refresh()

    def set_duration(self, duration: float):
        """Set the total duration (for display even without annotations)."""
        self._duration = duration
        if self._annotations:
            self._annotations.duration = duration
        self._plot.setXRange(0, duration, padding=0)

    def _rebuild_tier_items(self):
        """Rebuild the tier display items."""
        # Remove old items and their associated text items
        for item in self._tier_items:
            # Remove text items that were added to the plot
            for text_item in item._text_items:
                self._plot.removeItem(text_item)
            for duration_item in item._duration_items:
                self._plot.removeItem(duration_item)
            if item._name_item is not None:
                self._plot.removeItem(item._name_item)
            # Remove the tier item itself
            self._plot.removeItem(item)
        self._tier_items.clear()

        if self._annotations is None:
            return

        # Create new tier items from bottom to top (tier 0 at top)
        num_tiers = self._annotations.num_tiers
        for i, tier in enumerate(self._annotations.get_tiers()):
            y_pos = (num_tiers - 1 - i) * self.TIER_HEIGHT
            item = TierItem(tier, y_pos, self.TIER_HEIGHT)
            self._tier_items.append(item)
            self._plot.addItem(item)

    def _update_y_range(self):
        """Update the Y axis range based on number of tiers."""
        if self._annotations is None or self._annotations.num_tiers == 0:
            self._plot.setYRange(0, self.TIER_HEIGHT, padding=0)
        else:
            total_height = self._annotations.num_tiers * self.TIER_HEIGHT
            self._plot.setYRange(0, total_height, padding=0.02)

    def refresh(self):
        """Refresh the display after data changes."""
        view_range = self._plot.viewRange()[0]  # Get current X range
        for item in self._tier_items:
            item.prepareGeometryChange()  # Force geometry update
            item.update()
            item.update_text_items(self._plot, view_range)  # Update text labels
        # Also update the plot widget itself
        self.viewport().update()

    def set_cursor_position(self, time: float):
        """Set the playback cursor position."""
        self._cursor_time = time
        self._cursor_line.setPos(time)

    def set_selection(self, start: float, end: float):
        """Set the selection region."""
        self._selection_start = min(start, end)
        self._selection_end = max(start, end)
        self._selection_region.setRegion([self._selection_start, self._selection_end])
        self._selection_region.show()

    def clear_selection(self):
        """Clear the selection region."""
        self._selection_start = None
        self._selection_end = None
        self._selection_region.hide()

    def get_selection(self) -> tuple[float, float] | None:
        """Get current selection or None."""
        if self._selection_start is not None and self._selection_end is not None:
            return (self._selection_start, self._selection_end)
        return None

    def get_view_range(self) -> tuple[float, float]:
        """Get the current visible time range."""
        view_range = self._plot.viewRange()
        return (view_range[0][0], view_range[0][1])

    def set_x_range(self, start: float, end: float):
        """Set the visible time range.

        Temporarily disconnects the range-change handler to avoid
        redundant update_text_items calls during synced view changes
        (the caller is responsible for triggering its own refresh).
        """
        self._plot.sigXRangeChanged.disconnect(self._on_x_range_changed)
        self._plot.setXRange(start, end, padding=0)
        self._plot.sigXRangeChanged.connect(self._on_x_range_changed)
        # Lightweight update: reposition text for the new view range
        self._update_visible_text(start, end)

    def _update_visible_text(self, x_min: float, x_max: float):
        """Lightweight text update: rebuild text items for the visible range.

        Only recreates text items for intervals that are currently visible,
        avoiding the cost of removing/adding thousands of off-screen items
        on large TextGrids.
        """
        for item in self._tier_items:
            item.update()
            item.update_text_items(self._plot, (x_min, x_max))
        # Keep the in-place editor pinned to its interval as the view
        # changes (pan/zoom).  If the interval scrolls off-screen, commit
        # and hide.
        if self.is_editing_text():
            if not self._update_text_editor_geometry():
                self._hide_text_editor()

    def _on_x_range_changed(self):
        """Handle view range changes."""
        x_range = self._plot.viewRange()[0]
        self.time_range_changed.emit(x_range[0], x_range[1])
        # Lightweight update: reposition text for the new view range
        self._update_visible_text(x_range[0], x_range[1])

    def resizeEvent(self, ev):
        """Reposition the in-place editor when the widget is resized."""
        super().resizeEvent(ev)
        # pyqtgraph's GraphicsView.__init__ calls resizeEvent(None) before
        # our _setup_text_editor has run, so guard the attribute access.
        if not hasattr(self, '_text_editor'):
            return
        if self.is_editing_text():
            if not self._update_text_editor_geometry():
                self._hide_text_editor()

    def _on_selection_changed(self):
        """Handle selection region changes."""
        region = self._selection_region.getRegion()
        self._selection_start = region[0]
        self._selection_end = region[1]
        self.selection_changed.emit(region[0], region[1])

    def _get_tier_at_y(self, y: float) -> int | None:
        """Get the tier index at the given Y position."""
        if self._annotations is None:
            return None

        num_tiers = self._annotations.num_tiers
        tier_idx = num_tiers - 1 - int(y / self.TIER_HEIGHT)

        if 0 <= tier_idx < num_tiers:
            return tier_idx
        return None

    # Snap-to-grid constants
    SNAP_THRESHOLD = 0.015  # 15ms snap threshold

    def _get_snap_position(self, tier_idx: int, time: float,
                           moving: frozenset[int] = frozenset()) -> float:
        """Get snapped position if near a boundary in upper tiers.

        Returns the snapped time if within threshold of an upper tier boundary,
        otherwise returns the original time.  Tiers in ``moving`` (those
        moving along in a linked drag) are not snapped to.
        """
        if self._annotations is None or tier_idx <= 0:
            return time

        # Check boundaries in all upper tiers (lower indices)
        for upper_idx in range(tier_idx):
            if upper_idx in moving:
                continue
            upper_tier = self._annotations.get_tier(upper_idx)
            for boundary in upper_tier.boundaries:
                if abs(boundary - time) <= self.SNAP_THRESHOLD:
                    return boundary

        return time

    def _find_boundary_near(self, tier_idx: int, time: float, tolerance: float = 0.01) -> int | None:
        """Find boundary index near the given time."""
        if self._annotations is None:
            return None

        tier = self._annotations.get_tier(tier_idx)
        for i, boundary in enumerate(tier.boundaries):
            if abs(boundary - time) <= tolerance:
                return i
        return None

    def _doc_mode(self) -> bool:
        return self.doc_editor is not None and self.doc_editor.active()

    def _is_fixed(self, tier_idx: int, boundary_idx: int) -> bool:
        """``Tier.boundaries[boundary_idx]`` is a .mzd edge shown, not movable, on this tier."""
        return self._doc_mode() and self.doc_editor.is_fixed(tier_idx, boundary_idx + 1)

    def _draggable_boundary_near(self, tier_idx: int, time: float) -> int | None:
        b = self._find_boundary_near(tier_idx, time)
        return None if b is None or self._is_fixed(tier_idx, b) else b

    # ── .mzd documents: the editor's actions as the document's edits ────

    def push_doc_undo(self, doc: dict, move: Move | None = None):
        """The document before an edit: one undo step (DocEditor's ``push_undo``)."""
        self._push_undo('mzd', -1, (doc, move))

    def clear_undo(self):
        """Forget every undo (and redo) step (a document opened or closed: they name other tiers)."""
        self._undo_stack.clear()
        self._redo_stack.clear()

    def clear_redo(self):
        """Forget the undone steps (a new action was taken, here or elsewhere)."""
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def _mark_at(self, widget_point) -> tuple | None:
        """The .mzd deleted-phone mark under ``widget_point`` (viewport pixels): (tier_idx, Mark), or None."""
        if not self._doc_mode():
            return None
        pt = QPointF(widget_point)
        vt = self.viewportTransform()
        for ti, item in enumerate(self._tier_items):
            for m, r in item.mark_boxes(item.deviceTransform(vt)):
                if r.contains(pt):
                    return ti, m
        return None

    def viewportEvent(self, ev):
        """Tooltips on .mzd deleted-phone marks (who deleted it, what realises it)."""
        if ev.type() == QEvent.Type.ToolTip:
            hit = self._mark_at(ev.pos())
            if hit is not None:
                QToolTip.showText(ev.globalPos(), hit[1].title +
                                  '\nRight-click: fuse with a neighbour, unfuse, or restore', self.viewport())
                return True
            QToolTip.hideText()
        return super().viewportEvent(ev)

    def _doc_phone_menu(self, tier_idx: int, time: float, global_pos) -> bool:
        """Right-click on a placed phone of a .mzd phones tier: fuse it into a neighbour.  False: not one."""
        view = self.doc_editor.view
        if not 0 <= tier_idx < len(view.tiers) or view.tiers[tier_idx].kind != 'phones':
            return False
        iv = next((x for x in view.tiers[tier_idx].intervals if x.start <= time < x.end), None)
        if iv is None or iv.gap or not iv.path or 'p' not in iv.path:
            return False
        path = iv.path
        menu = QMenu(self)
        nxt = menu.addAction(f"Fuse /{iv.text}/ into the next phone")
        nxt.setToolTip("This phone's sound is realised by the next phone (coalescence): "
                       "it becomes a deleted slot tied to it")
        prv = menu.addAction(f"Fuse /{iv.text}/ into the previous phone")
        prv.setToolTip("This phone's sound is realised by the previous phone (coalescence): "
                       "it becomes a deleted slot tied to it")
        menu.setToolTipsVisible(True)
        action = menu.exec(global_pos)
        if action is not None:
            self._hide_text_editor()
            self.doc_editor.coalesce(path, 'next' if action is nxt else 'prev')
        return True

    def _doc_mark_menu(self, mark, global_pos):
        """Right-click on a deleted-phone mark: per phone in it, fuse / unfuse / restore."""
        menu = QMenu(self)
        sel = self.get_selection()
        if sel is not None and sel[1] - sel[0] <= 0:
            sel = None
        acts = {}
        for i, it in enumerate(mark.items):
            if i:
                menu.addSeparator()
            acts[menu.addAction(f"/{it.phone}/: realised by the next phone")] = ('coalesce', it.path, 'next')
            acts[menu.addAction(f"/{it.phone}/: realised by the previous phone")] = ('coalesce', it.path, 'prev')
            if it.into:
                acts[menu.addAction(f"/{it.phone}/: not realised (unfuse)")] = ('uncoalesce', it.path, None)
            a = menu.addAction(f"/{it.phone}/: restore at the selection")
            a.setToolTip("Place it again over the selected stretch")
            a.setEnabled(sel is not None)
            acts[a] = ('restore', it.path, None)
        menu.setToolTipsVisible(True)
        action = menu.exec(global_pos)
        if action is None or action not in acts:
            return
        what, path, d = acts[action]
        self._hide_text_editor()
        if what == 'coalesce':
            self.doc_editor.coalesce(path, d)
        elif what == 'uncoalesce':
            self.doc_editor.uncoalesce(path)
        elif sel is not None:
            self.doc_editor.restore(path, sel[0], sel[1])

    def _doc_split(self, tier_idx: int, time: float):
        """A boundary added on a document tier: split what is there."""
        self._hide_text_editor()
        self.doc_editor.split(tier_idx, time)

    def _doc_merge(self, tier_idx: int, boundary_idx: int):
        """A boundary removed on a document tier: join the two sides."""
        self._hide_text_editor()
        self._hovered_boundary_idx = None
        self.doc_editor.merge(tier_idx, boundary_idx + 1)

    # ── Moving boundaries (linked across tiers, REVIEW_SPEC §10) ────────

    def links_for(self, tier_idx: int, k: int) -> list[rb.BoundaryRef]:
        """The boundaries moved with boundary ``k`` of tier ``tier_idx`` (k = 1..n-1,
        between intervals k-1 and k): it and, with linking on, the other
        tiers' boundaries within 1 ms.  [] when it is not a boundary.
        """
        tiers = rb.tiers_of(self._annotations)
        ref = rb.BoundaryRef(tier_idx, k)
        if not rb.is_boundary(tiers, ref):
            return []
        if self._doc_mode():
            # A document's structure links its edges (a word's end is its
            # last phone's end), whatever the toggle
            return structural_links(self.doc_editor.view.tiers, ref)
        return rb.linked_boundaries(tiers, ref) if self.link_boundaries else [ref]

    def _apply_move(self, refs: list[rb.BoundaryRef], t: float) -> bool:
        """Move every boundary of ``refs`` to ``t``, or nothing when refused.

        Emits ``boundary_moved`` (the first ref) and ``boundaries_moved``.
        """
        if self._annotations is None or not refs:
            return False
        tiers = rb.tiers_of(self._annotations)
        if not rb.is_boundary(tiers, refs[0]):
            return False
        frm = rb.boundary_time(tiers, refs[0])
        if frm == t or not rb.move_allowed(tiers, refs, t):
            return False
        for r in refs:
            self._annotations.get_tier(r.tier).move_boundary(r.index - 1, t)
        self.refresh()
        self._follow_selection(refs)
        if not self._doc_mode():
            # (a document's tiers change only when the drag's edit is applied)
            self.boundary_moved.emit(refs[0].tier, refs[0].index - 1, t)
        self.boundaries_moved.emit([tiers[r.tier].name for r in refs], frm, t)
        return True

    def _follow_selection(self, refs: list[rb.BoundaryRef]):
        """A selected interval on a moved tier: the selection follows it."""
        if (self._selected_tier_idx is None or self._selected_interval_idx is None
                or all(r.tier != self._selected_tier_idx for r in refs)):
            return
        try:
            rng = self._tier_items[self._selected_tier_idx].get_selected_range_times() \
                if self._selected_tier_idx < len(self._tier_items) else None
            if rng is None:
                iv = self._annotations.get_tier(self._selected_tier_idx).get_interval(
                    self._selected_interval_idx)
                rng = (iv.start, iv.end)
            self._selection_start, self._selection_end = rng
            self._selection_region.setRegion(list(rng))
            self.selection_changed.emit(*rng)
        except (IndexError, ValueError):
            pass

    def move_boundary_to(self, tier_idx: int, k: int, t: float) -> bool:
        """Move boundary ``k`` of tier ``tier_idx`` (and, with linking on, its
        linked boundaries) to ``t`` as one undoable step.  False when refused
        (not a boundary, or it would reach a neighbouring boundary).
        """
        refs = self.links_for(tier_idx, k)
        if not refs:
            return False
        tiers = rb.tiers_of(self._annotations)
        frm = rb.boundary_time(tiers, refs[0])
        if self._doc_mode():
            if frm == t or not rb.move_allowed(tiers, refs, t):
                return False
            names = [tiers[r.tier].name for r in refs]
            if not self.doc_editor.move(refs, t, Move(names, frm, t)):
                return False
            self.boundaries_moved.emit(names, frm, t)
            return True
        if not self._apply_move(refs, t):
            return False
        self._push_undo('move_boundaries', tier_idx, (refs, frm, t))
        self.boundary_move_committed.emit()
        return True

    def _begin_boundary_drag(self, tier_idx: int, boundary_idx: int):
        """A drag of ``Tier.boundaries[boundary_idx]`` starts: fix the linked set."""
        self._dragging_boundary = (tier_idx, boundary_idx)
        self._drag_links = self.links_for(tier_idx, boundary_idx + 1)
        tier = self._annotations.get_tier(tier_idx)
        self._drag_from = tier.boundaries[boundary_idx]

    def _drag_boundary_to(self, x: float) -> bool:
        """The drag is at ``x``: move the drag's boundaries there (snapped)."""
        if self._dragging_boundary is None or not self._drag_links:
            return False
        tier_idx, _ = self._dragging_boundary
        moving = frozenset(r.tier for r in self._drag_links)
        snapped = self._get_snap_position(tier_idx, x, moving)
        return self._apply_move(self._drag_links, snapped)

    def _end_boundary_drag(self):
        """The drag ends: one undo step for the whole (linked) move, if it moved."""
        links, frm = self._drag_links, self._drag_from
        self._dragging_boundary = None
        self._drag_links = None
        self._drag_from = None
        if not links or frm is None or self._annotations is None:
            return
        tiers = rb.tiers_of(self._annotations)
        if not rb.is_boundary(tiers, links[0]):
            return
        to = rb.boundary_time(tiers, links[0])
        if to != frm and self._doc_mode():
            # The document takes the drag as one edit, or refuses it (and
            # draws its tiers again: the boundaries go back, rows follow)
            names = [tiers[r.tier].name for r in links]
            if not self.doc_editor.move(links, to, Move(names, frm, to)):
                self.boundaries_moved.emit(names, to, frm)
        elif to != frm:
            self._push_undo('move_boundaries', links[0].tier, (links, frm, to))
            self.boundary_move_committed.emit()

    def mousePressEvent(self, ev):
        """Handle mouse press - single click selects interval or drags boundary."""
        if ev.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(ev.position().toPoint())
            pos = self._plot.vb.mapSceneToView(scene_pos)
            x, y = pos.x(), pos.y()
            self._click_start_pos = x

            tier_idx = self._get_tier_at_y(y)

            if tier_idx is not None and self._annotations:
                # Any click on a tier marks it as active — covers
                # boundary drags, play-button clicks, and the
                # interval-select path below.
                self._annotations.active_tier_index = tier_idx
                # Check if clicking on a play button
                if tier_idx < len(self._tier_items):
                    view_range = self.get_view_range()
                    tier_item = self._tier_items[tier_idx]
                    play_btn_interval = tier_item.get_play_button_at(x, y, view_range)
                    if play_btn_interval is not None:
                        # Play the whole selected range (single-interval
                        # selection still works — the range is just one).
                        rng_times = tier_item.get_selected_range_times()
                        if rng_times is not None:
                            self.interval_play_requested.emit(*rng_times)
                        ev.accept()
                        return

                # Check if clicking near a boundary (for dragging)
                boundary_idx = self._draggable_boundary_near(tier_idx, x)
                if boundary_idx is not None:
                    self._begin_boundary_drag(tier_idx, boundary_idx)
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    ev.accept()
                    return

                # Single or shift-click on tier = select interval(s).
                tier = self._annotations.get_tier(tier_idx)
                try:
                    interval_idx, interval = tier.get_interval_at_time(x)

                    shift_held = bool(
                        ev.modifiers() & Qt.KeyboardModifier.ShiftModifier
                    )
                    # Shift only extends if we already have an anchor
                    # on the *same* tier; otherwise it behaves as a
                    # plain click and resets the anchor.  Same-tier
                    # constraint matches the AskUserQuestion answer.
                    extending = (shift_held
                                 and self._anchor_interval_idx is not None
                                 and self._selected_tier_idx == tier_idx)

                    if not extending:
                        self._clear_interval_selection()
                        self._selected_tier_idx = tier_idx
                        self._anchor_interval_idx = interval_idx

                    self._selected_interval_idx = interval_idx
                    self._apply_range_selection()
                    # Show text editor only for single-interval selection.
                    if self._anchor_interval_idx == self._selected_interval_idx:
                        self._show_text_editor()
                    else:
                        self._hide_text_editor()

                except ValueError:
                    pass

            # Update cursor position
            self._cursor_time = x
            self._cursor_line.setPos(x)
            self.cursor_moved.emit(x)
            ev.accept()
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        """Handle mouse move - cursor follows mouse over tiers."""
        scene_pos = self.mapToScene(ev.position().toPoint())
        pos = self._plot.vb.mapSceneToView(scene_pos)
        x, y = pos.x(), pos.y()

        if self._dragging_boundary is not None:
            # Dragging a boundary (and the ones linked to it), snapped to
            # upper tiers' boundaries if close; the selection follows
            self._drag_boundary_to(x)

            # Update cursor position to follow the drag
            self._cursor_time = x
            self._cursor_line.setPos(x)
            self.cursor_moved.emit(x)

            ev.accept()
            return

        # Update cursor line to follow mouse when hovering over tiers
        tier_idx = self._get_tier_at_y(y)
        self._hovered_tier_idx = tier_idx  # Track hovered tier for keyboard operations
        if tier_idx is not None and self._annotations:
            # Show cursor at mouse position and notify other widgets
            self._cursor_time = x
            self._cursor_line.setPos(x)
            self.cursor_moved.emit(x)  # Sync cursor with waveform/spectrogram

            # Check for play button hover
            if tier_idx < len(self._tier_items):
                view_range = self.get_view_range()
                play_btn_interval = self._tier_items[tier_idx].get_play_button_at(x, y, view_range)
                if play_btn_interval is not None:
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
                    self._tier_items[tier_idx].set_hovered_play_button(play_btn_interval)
                    self._tier_items[tier_idx].set_hovered_boundary(None)
                    self._hovered_boundary_idx = None
                else:
                    self._tier_items[tier_idx].set_hovered_play_button(None)

                    # Check for boundary proximity for drag cursor
                    boundary_idx = self._draggable_boundary_near(tier_idx, x)
                    if boundary_idx is not None:
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                        self._tier_items[tier_idx].set_hovered_boundary(boundary_idx)
                        self._hovered_boundary_idx = boundary_idx
                    else:
                        self.setCursor(Qt.CursorShape.CrossCursor)
                        self._tier_items[tier_idx].set_hovered_boundary(None)
                        self._hovered_boundary_idx = None

            # Clear hover state on other tiers
            for i, item in enumerate(self._tier_items):
                if i != tier_idx:
                    item.set_hovered_boundary(None)
                    item.set_hovered_play_button(None)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self._hovered_boundary_idx = None
            # Clear hovered state on all tiers
            for item in self._tier_items:
                item.set_hovered_boundary(None)
                item.set_hovered_play_button(None)

        ev.accept()

    def mouseReleaseEvent(self, ev):
        """Handle mouse release."""
        if ev.button() == Qt.MouseButton.LeftButton:
            if self._dragging_boundary is not None:
                self._end_boundary_drag()
                self.setCursor(Qt.CursorShape.CrossCursor)
                ev.accept()
                return
            ev.accept()
        else:
            super().mouseReleaseEvent(ev)

    def enterEvent(self, ev):
        """Grab focus when mouse enters so keyboard shortcuts work."""
        self.setFocus()
        super().enterEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        """Handle double-click to add a boundary."""
        if ev.button() == Qt.MouseButton.LeftButton:
            self._add_boundary_at_widget_point(ev.position().toPoint())
            ev.accept()
        else:
            super().mouseDoubleClickEvent(ev)

    def _add_boundary_at_widget_point(self, widget_point):
        """Add a boundary at the given widget-space point.

        Shared by mouseDoubleClickEvent and the text-editor double-click
        forwarder (the QLineEdit covers the selected interval, so without
        forwarding, double-clicks inside the selected interval would never
        reach this widget).
        """
        scene_pos = self.mapToScene(widget_point)
        pos = self._plot.vb.mapSceneToView(scene_pos)
        x, y = pos.x(), pos.y()

        tier_idx = self._get_tier_at_y(y)
        if tier_idx is None or not self._annotations:
            return

        tier = self._annotations.get_tier(tier_idx)
        snapped_x = self._get_snap_position(tier_idx, x)
        if self._doc_mode():
            self._doc_split(tier_idx, snapped_x)
            return

        try:
            tier.add_boundary(snapped_x)
            self._push_undo('add_boundary', tier_idx, snapped_x)
            self.refresh()
            self.boundary_added.emit(tier_idx, snapped_x)

            if self._selected_tier_idx == tier_idx:
                try:
                    interval_idx, interval = tier.get_interval_at_time(snapped_x)
                    # Adding a boundary collapses any range selection
                    # back to single — the new interval boundaries
                    # may not align with the old anchor anyway.
                    self._selected_interval_idx = interval_idx
                    self._anchor_interval_idx = interval_idx
                    self._apply_range_selection()
                    # The selected interval just changed bounds; reposition
                    # the inline editor to match the new (smaller) interval.
                    if self._text_editor.isVisible():
                        self._text_edit_interval_idx = interval_idx
                        if not self._update_text_editor_geometry():
                            self._hide_text_editor()
                except ValueError:
                    pass
        except ValueError:
            pass  # Boundary already exists or outside range

    def contextMenuEvent(self, ev):
        """Right-click: remove a boundary; in a .mzd document also a deleted
        phone's mark (fuse / unfuse / restore) and a phone (fuse it into a neighbour)."""
        hit = self._mark_at(ev.pos())
        if hit is not None:
            self._doc_mark_menu(hit[1], ev.globalPos())
            ev.accept()
            return
        scene_pos = self.mapToScene(ev.pos())
        pos = self._plot.vb.mapSceneToView(scene_pos)
        x, y = pos.x(), pos.y()

        tier_idx = self._get_tier_at_y(y)
        if tier_idx is None or self._annotations is None:
            super().contextMenuEvent(ev)
            return

        tier = self._annotations.get_tier(tier_idx)

        # Check if near a boundary
        boundary_idx = self._find_boundary_near(tier_idx, x)
        if boundary_idx is not None:
            boundary_time = tier.boundaries[boundary_idx]

            menu = QMenu(self)
            remove_action = menu.addAction("Remove")

            action = menu.exec(ev.globalPos())
            if action == remove_action and self._doc_mode():
                self._doc_merge(tier_idx, boundary_idx)
            elif action == remove_action:
                self._push_undo('remove_boundary', tier_idx, boundary_time)
                tier.remove_boundary(boundary_idx)
                self._clear_interval_selection()
                self.refresh()
                self.boundary_removed.emit(tier_idx, boundary_idx)

            ev.accept()
            return

        if self._doc_mode() and self._doc_phone_menu(tier_idx, x, ev.globalPos()):
            ev.accept()
            return

        super().contextMenuEvent(ev)

    def _clear_interval_selection(self):
        """Clear the currently selected interval and its anchor."""
        if self._selected_tier_idx is not None and self._selected_tier_idx < len(self._tier_items):
            self._tier_items[self._selected_tier_idx].set_selected_interval(None)
        self._selected_tier_idx = None
        self._selected_interval_idx = None
        self._anchor_interval_idx = None

    def _apply_range_selection(self):
        """Push the current ``(anchor, extent)`` to the visible state.

        Updates the tier's range highlight, the time-range selection
        region, and emits ``selection_changed`` / ``interval_selected``
        for the extent.  Caller is responsible for showing/hiding
        the inline label editor.
        """
        if (self._selected_tier_idx is None
                or self._selected_interval_idx is None
                or self._anchor_interval_idx is None
                or self._annotations is None):
            return
        tier_idx = self._selected_tier_idx
        anchor = self._anchor_interval_idx
        extent = self._selected_interval_idx
        first, last = (anchor, extent) if anchor <= extent else (extent, anchor)

        try:
            tier = self._annotations.get_tier(tier_idx)
            all_times = tier.get_all_times()
            n_intervals = len(all_times) - 1
            first = max(0, min(n_intervals - 1, first))
            last = max(first, min(n_intervals - 1, last))
            range_start = all_times[first]
            range_end = all_times[last + 1]
        except (IndexError, ValueError):
            return

        if tier_idx < len(self._tier_items):
            self._tier_items[tier_idx].set_selected_range(first, last)

        self._selection_start = range_start
        self._selection_end = range_end
        self._selection_region.setRegion([range_start, range_end])
        self._selection_region.show()

        self.interval_selected.emit(tier_idx, extent)
        self.selection_changed.emit(range_start, range_end)

    def get_selected_interval(self) -> tuple[int, int, str] | None:
        """Get the currently selected interval info.

        Returns (tier_idx, interval_idx, current_text) or None.
        """
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return None
        if self._annotations is None:
            return None
        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            text = tier.get_interval_text(self._selected_interval_idx)
            return (self._selected_tier_idx, self._selected_interval_idx, text)
        except (IndexError, ValueError):
            return None

    def keyPressEvent(self, ev):
        """Handle keyboard shortcuts and text input for selected interval."""
        if self._annotations is None:
            super().keyPressEvent(ev)
            return

        # Ctrl+Z / Cmd+Z: don't handle here, let it propagate to main window
        if ev.key() == Qt.Key.Key_Z and (ev.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)):
            ev.ignore()  # Explicitly ignore so it propagates
            return

        # Shift+Left / Shift+Right: extend the selection range by one
        # interval, anchored at ``_anchor_interval_idx``.  Only fires
        # when something is selected; otherwise propagates so plain
        # arrow-pan still works.
        if (ev.modifiers() & Qt.KeyboardModifier.ShiftModifier
                and ev.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
                and self._selected_tier_idx is not None
                and self._selected_interval_idx is not None
                and self._anchor_interval_idx is not None):
            self._hide_text_editor()
            tier = self._annotations.get_tier(self._selected_tier_idx)
            n = tier.num_intervals
            delta = -1 if ev.key() == Qt.Key.Key_Left else 1
            new_extent = max(0, min(n - 1, self._selected_interval_idx + delta))
            if new_extent != self._selected_interval_idx:
                self._selected_interval_idx = new_extent
                self._apply_range_selection()
            ev.accept()
            return

        # If text editor is active, let it handle the event (don't add boundaries etc.)
        if self.is_editing_text():
            # Handle Escape to close editor
            if ev.key() == Qt.Key.Key_Escape:
                self._hide_text_editor()
                self._clear_interval_selection()
                self.clear_selection()
                self.refresh()
                ev.accept()
                return
            # Handle Delete to remove hovered boundary (even while editing text)
            if ev.key() == Qt.Key.Key_Delete and self._hovered_boundary_idx is not None:
                self._delete_hovered_boundary()
                ev.accept()
                return
            # All other keys are handled by the QLineEdit
            return

        # Check if we have a selected interval for text editing
        if self._selected_tier_idx is not None and self._selected_interval_idx is not None:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            # Validate that the selected interval still exists
            intervals = tier.get_intervals()
            if self._selected_interval_idx >= len(intervals):
                # Selection is invalid, clear it
                self._clear_interval_selection()
                self.clear_selection()
                self.refresh()
                super().keyPressEvent(ev)
                return
            current_text = tier.get_interval_text(self._selected_interval_idx)

            # A document's labels change through the inline editor only
            # (its edit is applied when the editor closes)
            if self._doc_mode() and (ev.key() == Qt.Key.Key_Backspace
                                     or (ev.text() and ev.text().isprintable()
                                         and ev.key() != Qt.Key.Key_Space)):
                self._show_text_editor()
                ev.accept()
                return

            # Handle text input
            if ev.key() == Qt.Key.Key_Backspace:
                # Delete last character
                if current_text:
                    new_text = current_text[:-1]
                    tier.set_interval_text(self._selected_interval_idx, new_text)
                    self.refresh()
                    self.interval_text_changed.emit(
                        self._selected_tier_idx, self._selected_interval_idx, new_text
                    )
                ev.accept()
                return
            elif ev.key() == Qt.Key.Key_Escape:
                # Deselect interval
                self._clear_interval_selection()
                self.clear_selection()
                self.refresh()
                ev.accept()
                return
            elif ev.key() == Qt.Key.Key_Return or ev.key() == Qt.Key.Key_Enter:
                # Confirm and deselect
                self._clear_interval_selection()
                self.refresh()
                ev.accept()
                return
            elif ev.key() == Qt.Key.Key_Space:
                # Play the selected interval
                interval = tier.get_interval(self._selected_interval_idx)
                self.interval_play_requested.emit(interval.start, interval.end)
                ev.accept()
                return
            elif ev.text() and ev.text().isprintable():
                # Add character to text
                new_text = current_text + ev.text()
                tier.set_interval_text(self._selected_interval_idx, new_text)
                self.refresh()
                self.interval_text_changed.emit(
                    self._selected_tier_idx, self._selected_interval_idx, new_text
                )
                ev.accept()
                return

        # No interval selected - handle other shortcuts

        # Enter/Return - add boundary at cursor (legacy, now double-click does this)
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            # Check if we should ignore this Enter (from text editor closing)
            if self._ignore_next_enter:
                self._ignore_next_enter = False
                ev.accept()
                return
            # Use hovered tier (where mouse is), then selected tier, then active tier
            if self._hovered_tier_idx is not None:
                tier_idx = self._hovered_tier_idx
            elif self._selected_tier_idx is not None:
                tier_idx = self._selected_tier_idx
            else:
                tier_idx = self._annotations.active_tier_index

            if tier_idx is not None and tier_idx < self._annotations.num_tiers:
                tier = self._annotations.get_tier(tier_idx)
                # Snap to upper tier boundaries if close
                snapped_time = self._get_snap_position(tier_idx, self._cursor_time)
                if self._doc_mode():
                    self._doc_split(tier_idx, snapped_time)
                    ev.accept()
                    return
                try:
                    tier.add_boundary(snapped_time)
                    self._push_undo('add_boundary', tier_idx, snapped_time)
                    self.refresh()
                    self.boundary_added.emit(tier_idx, snapped_time)
                except ValueError:
                    pass  # Boundary already exists or outside range
            ev.accept()

        # Delete key - remove the hovered boundary (the one that's highlighted)
        elif ev.key() == Qt.Key.Key_Delete:
            self._delete_hovered_boundary()
            ev.accept()

        # Number keys 1-5 (switch active tier) are handled by
        # MainWindow.keyPressEvent so they include a status-bar
        # message and an editor refresh — let those propagate.
        else:
            super().keyPressEvent(ev)

    def wheelEvent(self, ev):
        """Handle scroll wheel: vertical = zoom, horizontal = pan."""
        x_min, x_max = self.get_view_range()
        x_range = x_max - x_min

        delta_x = ev.angleDelta().x()
        delta_y = ev.angleDelta().y()

        # Horizontal scroll = pan only (no zoom)
        if delta_x != 0:
            pan_amount = x_range * 0.05 * (-delta_x / 120.0)
            new_min = x_min + pan_amount
            new_max = x_max + pan_amount

            # Clamp to bounds
            if new_min < 0:
                new_max -= new_min
                new_min = 0
            if new_max > self._duration:
                new_min -= (new_max - self._duration)
                new_max = self._duration
                new_min = max(0, new_min)

            self._plot.setXRange(new_min, new_max, padding=0)

        # Vertical scroll = zoom only, centered on mouse position
        if delta_y != 0 and delta_x == 0:
            min_view = config['analysis']['min_view_duration']
            # Don't zoom in past the configured minimum view width.
            if delta_y > 0 and x_range <= min_view:
                ev.accept()
                return

            # Get mouse position in view coordinates
            scene_pos = self.mapToScene(ev.position().toPoint())
            pos = self._plot.vb.mapSceneToView(scene_pos)
            mouse_x = pos.x()

            # Clamp mouse position to valid range
            mouse_x = max(x_min, min(x_max, mouse_x))

            if delta_y > 0:
                factor = 0.9  # Zoom in
            else:
                factor = 1.1  # Zoom out

            # Calculate new range keeping mouse position fixed
            left_frac = (mouse_x - x_min) / x_range
            new_range = max(x_range * factor, min_view)

            new_min = mouse_x - left_frac * new_range
            new_max = mouse_x + (1 - left_frac) * new_range

            # Clamp to bounds
            if new_min < 0:
                new_max -= new_min
                new_min = 0
            if new_max > self._duration:
                new_min -= (new_max - self._duration)
                new_max = self._duration
                new_min = max(0, new_min)

            self._plot.setXRange(new_min, new_max, padding=0)

        ev.accept()

    def add_boundary_at_cursor(self):
        """Add a boundary at the current cursor position."""
        if self._annotations is None:
            return

        tier = self._annotations.active_tier
        if tier is None:
            return
        if self._doc_mode():
            self._doc_split(self._annotations.active_tier_index, self._cursor_time)
            return

        try:
            tier.add_boundary(self._cursor_time)
            self._push_undo('add_boundary', self._annotations.active_tier_index, self._cursor_time)
            self.refresh()
            self.boundary_added.emit(
                self._annotations.active_tier_index,
                self._cursor_time
            )
        except ValueError:
            pass

    def remove_nearest_boundary(self):
        """Remove the boundary nearest to the cursor."""
        if self._annotations is None:
            return

        tier_idx = self._annotations.active_tier_index
        tier = self._annotations.active_tier
        if tier is None:
            return

        boundary_idx, _, _ = tier.find_nearest_boundary(self._cursor_time)
        if boundary_idx >= 0 and self._doc_mode():
            self._doc_merge(tier_idx, boundary_idx)
        elif boundary_idx >= 0:
            boundary_time = tier.boundaries[boundary_idx]
            tier.remove_boundary(boundary_idx)
            self._push_undo('remove_boundary', tier_idx, boundary_time)
            self.refresh()
            self.boundary_removed.emit(tier_idx, boundary_idx)

    def _delete_hovered_boundary(self):
        """Delete the currently hovered boundary (highlighted in orange)."""
        if self._annotations is None:
            return False

        if (self._hovered_tier_idx is None or
            self._hovered_boundary_idx is None or
            self._hovered_tier_idx >= self._annotations.num_tiers):
            return False

        tier_idx = self._hovered_tier_idx
        boundary_idx = self._hovered_boundary_idx
        if self._doc_mode():
            self._doc_merge(tier_idx, boundary_idx)
            return True
        tier = self._annotations.get_tier(tier_idx)
        # Save boundary time before removing for undo
        boundary_time = tier.boundaries[boundary_idx]
        tier.remove_boundary(boundary_idx)
        self._push_undo('remove_boundary', tier_idx, boundary_time)

        # Clear the hover state since boundary is gone
        self._hovered_boundary_idx = None
        if tier_idx < len(self._tier_items):
            self._tier_items[tier_idx].set_hovered_boundary(None)

        # Clear selection since interval bounds changed
        self._clear_interval_selection()
        self.clear_selection()
        self.refresh()
        self.boundary_removed.emit(tier_idx, boundary_idx)
        return True

    def _push_undo(self, action_type: str, tier_idx: int, data):
        """Push a new action to the undo stack (the undone ones can't be redone now)."""
        self._redo_stack.clear()
        self._append_undo(action_type, tier_idx, data)

    def _append_undo(self, action_type: str, tier_idx: int, data):
        # When boundaries change, text undo entries become invalid (interval indices shift)
        if action_type in ('add_boundary', 'remove_boundary'):
            self._clear_text_undo_for_tier(tier_idx)

        self._undo_stack.append((action_type, tier_idx, data))
        # Limit stack size
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def _clear_text_undo_for_tier(self, tier_idx: int):
        """Remove text undo entries for a tier (called when boundaries change)."""
        self._undo_stack = [
            entry for entry in self._undo_stack
            if not (entry[0] == 'set_text' and entry[1] == tier_idx)
        ]

    def undo(self) -> bool:
        """Undo the last action. Returns True if an action was undone."""
        if not self._undo_stack or self._annotations is None:
            return False

        action_type, tier_idx, data = self._undo_stack.pop()
        if action_type == 'mzd':
            # The document as it was (drawn again); a move's review rows go back
            doc, move = data
            self._hide_text_editor()
            if self.doc_editor is None or not self.doc_editor.active():
                return False
            # The document after the edit, for redo
            self._redo_stack.append(('mzd', -1, (doc, move, self.doc_editor.doc)))
            self.doc_editor.set_doc(doc)
            if move is not None:
                self.boundaries_moved.emit(list(move.tiers), move.to, move.frm)
            self._clear_interval_selection()
            self.clear_selection()
            self.refresh()
            return True
        tier = self._annotations.get_tier(tier_idx)

        if action_type == 'set_text':
            interval_idx, old_text = data
            try:
                new_text = tier.get_interval_text(interval_idx)
            except (IndexError, ValueError):
                new_text = None
            if new_text is not None:
                self._redo_stack.append(('set_text', tier_idx, (interval_idx, old_text, new_text)))
        else:
            self._redo_stack.append((action_type, tier_idx, data))

        if action_type == 'move_boundaries':
            # The whole (linked) move back, through the same path, so
            # listeners (review rows) follow it back too
            refs, frm, _to = data
            self._apply_move(refs, frm)

        elif action_type == 'add_boundary':
            # Undo add boundary = remove it
            boundary_time = data
            # Find the boundary index
            for i, b in enumerate(tier.boundaries):
                if abs(b - boundary_time) < 0.001:
                    tier.remove_boundary(i)
                    break

        elif action_type == 'remove_boundary':
            # Undo remove boundary = add it back
            boundary_time = data
            try:
                tier.add_boundary(boundary_time)
            except ValueError:
                pass  # Boundary might already exist

        elif action_type == 'set_text':
            # Undo text change = restore old text
            interval_idx, old_text = data
            try:
                tier.set_interval_text(interval_idx, old_text)
            except (IndexError, ValueError):
                pass  # Interval might not exist anymore

        # Clear selection and refresh
        self._clear_interval_selection()
        self.clear_selection()
        self._hide_text_editor()
        self.refresh()
        return True

    def redo(self) -> bool:
        """Re-apply the last undone action (back on the undo stack).  True if one was redone."""
        if not self._redo_stack or self._annotations is None:
            return False

        action_type, tier_idx, data = self._redo_stack.pop()
        if action_type == 'mzd':
            # The document as the edit left it; a move's review rows follow forwards
            before, move, after = data
            self._hide_text_editor()
            if self.doc_editor is None or not self.doc_editor.active():
                return False
            self._append_undo('mzd', -1, (before, move))
            self.doc_editor.set_doc(after)
            if move is not None:
                self.boundaries_moved.emit(list(move.tiers), move.frm, move.to)
            self._clear_interval_selection()
            self.clear_selection()
            self.refresh()
            return True
        if not 0 <= tier_idx < self._annotations.num_tiers:
            return False
        tier = self._annotations.get_tier(tier_idx)

        if action_type == 'move_boundaries':
            # The same (linked) move again, through the same path, so
            # listeners (review rows) follow it forwards
            refs, frm, to = data
            if not self._apply_move(refs, to):
                return False
            self._append_undo(action_type, tier_idx, data)

        elif action_type == 'add_boundary':
            try:
                tier.add_boundary(data)
            except ValueError:
                return False
            self._append_undo(action_type, tier_idx, data)

        elif action_type == 'remove_boundary':
            for i, b in enumerate(tier.boundaries):
                if abs(b - data) < 0.001:
                    tier.remove_boundary(i)
                    break
            else:
                return False
            self._append_undo(action_type, tier_idx, data)

        elif action_type == 'set_text':
            interval_idx, old_text, new_text = data
            try:
                tier.set_interval_text(interval_idx, new_text)
            except (IndexError, ValueError):
                return False
            self._append_undo('set_text', tier_idx, (interval_idx, old_text))

        self._clear_interval_selection()
        self.clear_selection()
        self._hide_text_editor()
        self.refresh()
        return True

    def play_interval_at_cursor(self):
        """Request playback of the interval at the cursor."""
        if self._annotations is None:
            return

        tier = self._annotations.active_tier
        if tier is None:
            return

        try:
            _, interval = tier.get_interval_at_time(self._cursor_time)
            self.interval_play_requested.emit(interval.start, interval.end)
        except ValueError:
            pass

    def _show_text_editor(self):
        """Enter in-place edit mode for the selected interval.

        Sizes / positions the QLineEdit to cover the interval exactly and
        styles it to match the selected-interval fill, so the result
        looks like the interval itself has become editable.
        """
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return
        if self._annotations is None:
            return

        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            current_text = tier.get_interval_text(self._selected_interval_idx)

            # Save original text for undo
            self._text_edit_original = current_text
            self._text_edit_tier_idx = self._selected_tier_idx
            self._text_edit_interval_idx = self._selected_interval_idx

            # Block signals so the initial ``setText`` doesn't fire
            # ``textChanged`` and dirty-flag the document — selecting
            # an interval should not count as an edit.
            self._text_editor.blockSignals(True)
            try:
                self._text_editor.setText(current_text)
            finally:
                self._text_editor.blockSignals(False)
            if not self._update_text_editor_geometry():
                # Interval off-screen — don't show.
                self._text_edit_original = None
                self._text_edit_tier_idx = None
                self._text_edit_interval_idx = None
                return
            self._text_editor.show()
            self._text_editor.setFocus()
            self._text_editor.selectAll()

        except (IndexError, ValueError):
            pass

    # Reserve this many widget pixels on the left of the editor so the
    # ▶ play button remains clickable while editing.  The play button
    # scales with zoom, but ~30 px covers it at all reasonable view
    # widths.
    _TEXT_EDITOR_PLAY_BTN_GUTTER_PX = 30
    # Floor on editor width — short intervals still get a clickable
    # field instead of a sliver.
    _TEXT_EDITOR_MIN_WIDTH_PX = 20

    def _update_text_editor_geometry(self) -> bool:
        """Size/position ``self._text_editor`` to match the edited interval.

        Returns True on success, False if the interval is fully off-screen
        or the tracking state is inconsistent (caller should hide in the
        latter case).
        """
        tier_idx = self._text_edit_tier_idx
        iv_idx = self._text_edit_interval_idx
        if (tier_idx is None or iv_idx is None
                or self._annotations is None):
            return False
        try:
            tier = self._annotations.get_tier(tier_idx)
            interval = tier.get_interval(iv_idx)
        except (IndexError, ValueError):
            return False

        num_tiers = self._annotations.num_tiers
        tier_bottom_view = (num_tiers - 1 - tier_idx) * self.TIER_HEIGHT
        tier_top_view = tier_bottom_view + self.TIER_HEIGHT

        view = self._plot.vb
        # View y increases upward; mapViewToScene handles the flip so
        # scene_tl is the top-left corner in screen orientation.
        scene_tl = view.mapViewToScene(QPointF(interval.start, tier_top_view))
        scene_br = view.mapViewToScene(QPointF(interval.end, tier_bottom_view))
        widget_tl = self.mapFromScene(scene_tl)
        widget_br = self.mapFromScene(scene_br)

        iv_left = widget_tl.x()
        iv_right = widget_br.x()
        iv_top = widget_tl.y()
        iv_bottom = widget_br.y()

        # Plot area in widget coords — this is where the editor must
        # live.  ``self.width()`` would include axis labels and any
        # right-side margin, which is wider than the actual plot;
        # without clipping to the ViewBox's rect, an interval that
        # extends past the right edge produces a QLineEdit that
        # bleeds into the surrounding UI.
        vb_scene = view.sceneBoundingRect()
        plot_tl = self.mapFromScene(vb_scene.topLeft())
        plot_br = self.mapFromScene(vb_scene.bottomRight())
        plot_left = plot_tl.x()
        plot_right = plot_br.x()

        # Fully off-screen → commit will be handled by caller; no placement.
        if iv_right < plot_left or iv_left > plot_right:
            return False

        # Reserve the play-button gutter only when the interval's
        # left edge is on-screen — if it isn't, the play button is
        # off-screen too and there's nothing to leave room for.
        if iv_left >= plot_left:
            x = iv_left + self._TEXT_EDITOR_PLAY_BTN_GUTTER_PX
        else:
            x = plot_left
        # Clip to the plot area on the right.
        right = min(plot_right, iv_right)
        width = max(self._TEXT_EDITOR_MIN_WIDTH_PX, right - x)
        y = iv_top
        height = max(1, iv_bottom - iv_top)

        # Praat-like text positioning: the visible text should anchor
        # to the visible portion of the interval, not float in the
        # middle of the visible slice.  Otherwise a wide leading
        # glyph (e.g. ʃ) gets clipped on the left when the interval
        # extends past the right edge and there's not much room.
        # Heuristic: if the interval extends off-screen on the right
        # only, anchor text to the left of the QLineEdit (so the
        # leading characters are always visible); if off-screen on
        # the left only, anchor to the right.  Otherwise (both
        # visible, or both off-screen) keep centred.
        left_off = iv_left < plot_left
        right_off = iv_right > plot_right
        if right_off and not left_off:
            self._text_editor.setAlignment(Qt.AlignmentFlag.AlignLeft)
        elif left_off and not right_off:
            self._text_editor.setAlignment(Qt.AlignmentFlag.AlignRight)
        else:
            self._text_editor.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._text_editor.setGeometry(int(x), int(y), int(width), int(height))
        return True

    def _hide_text_editor(self):
        """Hide the inline text editor and restore focus to main widget."""
        # Check if text changed and push to undo stack
        text_changed = False
        tier_idx = self._text_edit_tier_idx
        interval_idx = self._text_edit_interval_idx

        if (self._doc_mode() and self._text_edit_original is not None and
                tier_idx is not None and interval_idx is not None):
            # A document: the typed label becomes the document's edit (or is
            # refused, and the label goes back) once the editor has closed
            original = self._text_edit_original
            typed = self._text_editor.text()
            self._text_edit_original = None
            self._text_edit_tier_idx = None
            self._text_edit_interval_idx = None
            self._text_editor.hide()
            self.setFocus()
            if typed != original:
                self.doc_editor.text(tier_idx, interval_idx, typed)
            return

        if (self._text_edit_original is not None and
            tier_idx is not None and
            interval_idx is not None and
            self._annotations is not None):
            try:
                tier = self._annotations.get_tier(tier_idx)
                current_text = tier.get_interval_text(interval_idx)
                if current_text != self._text_edit_original:
                    self._push_undo('set_text', tier_idx,
                                   (interval_idx, self._text_edit_original))
                    text_changed = True
            except (IndexError, ValueError):
                pass

        # Clear the tracking variables
        self._text_edit_original = None
        self._text_edit_tier_idx = None
        self._text_edit_interval_idx = None

        self._text_editor.hide()
        self.setFocus()  # Restore keyboard focus to the annotation editor

        # Emit signal after text edit is finalized (for global undo tracking)
        if text_changed and tier_idx is not None and interval_idx is not None:
            self.text_edit_finished.emit(tier_idx, interval_idx)

    def eventFilter(self, obj, event):
        """Handle events for child widgets."""
        if obj == self._text_editor:
            # Finalize edit when the editor loses focus.
            if event.type() == QEvent.Type.FocusOut:
                if self._text_editor.isVisible():
                    self._on_text_editor_return()
                return False
            # The inline editor covers the selected interval, so without
            # forwarding here, double-clicks inside the selected interval
            # never reach AnnotationEditorWidget.mouseDoubleClickEvent and
            # no boundary gets added. Map the click into our coords and
            # add the boundary directly.
            if (event.type() == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton):
                widget_point = self._text_editor.mapTo(self, event.position().toPoint())
                self._add_boundary_at_widget_point(widget_point)
                return True
        return super().eventFilter(obj, event)

    def _on_text_editor_enter(self):
        """Handle Enter key in text editor - confirm, close, and clear selection."""
        self._on_text_editor_return(clear_selection=True)

    def _on_text_editor_return(self, clear_selection: bool = False):
        """Handle text editor closing - confirm and close.

        Args:
            clear_selection: If True, also clear the interval selection.
                           Default is False to keep selection for play button clicks.
        """
        self._hide_text_editor()
        if clear_selection:
            self._clear_interval_selection()
        self.refresh()
        # Prevent the Enter key from also adding a boundary
        self._ignore_next_enter = True

    def _on_text_editor_changed(self, text: str):
        """Handle text changes in the editor - update interval immediately."""
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return
        if self._annotations is None:
            return

        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            tier.set_interval_text(self._selected_interval_idx, text)
            self.refresh()
            if not self._doc_mode():   # a document changes when the editor closes
                self.interval_text_changed.emit(
                    self._selected_tier_idx, self._selected_interval_idx, text
                )
        except (IndexError, ValueError):
            pass

    def is_editing_text(self) -> bool:
        """Check if the text editor is currently visible/active."""
        return self._text_editor.isVisible()

    def add_char_to_selected_interval(self, char: str):
        """Add a character to the currently selected interval's text."""
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return False
        if self._annotations is None:
            return False

        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            current_text = tier.get_interval_text(self._selected_interval_idx)
            new_text = current_text + char
            tier.set_interval_text(self._selected_interval_idx, new_text)
            self.refresh()
            self.interval_text_changed.emit(
                self._selected_tier_idx, self._selected_interval_idx, new_text
            )
            return True
        except (IndexError, ValueError):
            return False

    def delete_char_from_selected_interval(self):
        """Delete the last character from the selected interval's text."""
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return False
        if self._annotations is None:
            return False

        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            current_text = tier.get_interval_text(self._selected_interval_idx)
            if current_text:
                new_text = current_text[:-1]
                tier.set_interval_text(self._selected_interval_idx, new_text)
                self.refresh()
                self.interval_text_changed.emit(
                    self._selected_tier_idx, self._selected_interval_idx, new_text
                )
            return True
        except (IndexError, ValueError):
            return False

    def confirm_selected_interval(self):
        """Confirm editing and deselect the current interval."""
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return False

        self._hide_text_editor()
        self._clear_interval_selection()
        self.refresh()
        return True

    def deselect_interval(self):
        """Deselect the current interval and clear selection."""
        self._hide_text_editor()
        self._clear_interval_selection()
        self.clear_selection()
        self.refresh()

    def play_selected_interval(self):
        """Play the currently selected interval."""
        if self._selected_tier_idx is None or self._selected_interval_idx is None:
            return False
        if self._annotations is None:
            return False

        try:
            tier = self._annotations.get_tier(self._selected_tier_idx)
            interval = tier.get_interval(self._selected_interval_idx)
            self.interval_play_requested.emit(interval.start, interval.end)
            return True
        except (IndexError, ValueError):
            return False
