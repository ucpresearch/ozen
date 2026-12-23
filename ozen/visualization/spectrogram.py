"""
Spectrogram display widget with overlay tracks.

This module provides the SpectrogramWidget class for displaying spectrograms
with acoustic feature overlays. It's designed for speech analysis and
integrates with the rest of Ozen.

Features:
    - Time-frequency spectrogram display (computed externally)
    - Multiple colormap options (grayscale, viridis, inferno)
    - Overlay tracks for acoustic features:
        * Pitch (F0) - blue line with separate Y-axis
        * Formants (F1-F4) - red dots with bandwidth-based transparency
        * Intensity - yellow line
        * Center of Gravity (CoG) - green line
        * HNR (harmonics-to-noise) - purple dashed line
        * Spectral tilt - orange line
        * A1-P0 nasal ratio - cyan line
        * Nasal murmur ratio - magenta dashed line
    - Hover tooltip showing acoustic values at cursor
    - Synchronized view with waveform and annotation editor
    - Selection region for playback

Architecture:
    The widget inherits from pyqtgraph's GraphicsLayoutWidget to support
    multiple plot areas (main spectrogram + pitch axis). Acoustic overlays
    are rendered as PlotCurveItem objects that scale to the spectrogram's
    frequency range.

Signals:
    time_range_changed(start, end): Emitted when the visible range changes
    cursor_moved(time): Emitted when cursor position changes
    selection_changed(start, end): Emitted when selection changes
    selection_clicked(): Emitted when user clicks inside selection
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal, Qt, QRectF, QPointF
from PyQt6.QtGui import QColor, QTransform, QFont, QFontDatabase, QPainterPath, QPolygonF, QClipboard
from PyQt6.QtWidgets import QGraphicsItem, QMenu, QApplication

from ..analysis.acoustic import AcousticFeatures
from ..config import config
from .data_points import DataPoint, DataPointCollection
from . import overlays as overlay_registry


# Pre-built brushes for the formant bandwidth gradient (red → pink).
# Using per-point ``pg.mkBrush(r, g, b, a)`` in the overlay rebuild
# allocates a QBrush + QColor for every single formant sample — with
# 4 formants × ~1200 valid frames per 30 s view, that's ~5000 Qt
# object allocations per render and was the dominant pan-lag cost
# (measured at ~300 ms per overlay rebuild).  Quantising to 8 levels
# and indexing into a pre-built list brings the cost to one tiny
# numpy op + a bounded list-of-references.  Visually indistinguishable
# from the continuous gradient.
_FORMANT_BW_LEVELS = 8
_FORMANT_BW_BRUSHES = [
    pg.mkBrush(
        int(200 + (i / (_FORMANT_BW_LEVELS - 1)) * 55),    # 200 → 255
        int((i / (_FORMANT_BW_LEVELS - 1)) * 180),         #   0 → 180
        int((i / (_FORMANT_BW_LEVELS - 1)) * 180),         #   0 → 180
        255,
    )
    for i in range(_FORMANT_BW_LEVELS)
]


def create_spectrogram_colormap():
    """Create a Praat-like grayscale colormap (white=low, black=high)."""
    positions = [0.0, 1.0]
    colors = [
        (255, 255, 255, 255),  # White (low energy)
        (0, 0, 0, 255),        # Black (high energy)
    ]
    return pg.ColorMap(positions, colors)


def create_viridis_colormap():
    """Create a viridis-like colormap."""
    positions = [0.0, 0.25, 0.5, 0.75, 1.0]
    colors = [
        (68, 1, 84, 255),
        (59, 82, 139, 255),
        (33, 145, 140, 255),
        (94, 201, 98, 255),
        (253, 231, 37, 255),
    ]
    return pg.ColorMap(positions, colors)


def create_inferno_colormap():
    """Create an inferno-like colormap."""
    positions = [0.0, 0.25, 0.5, 0.75, 1.0]
    colors = [
        (0, 0, 4, 255),
        (87, 16, 110, 255),
        (188, 55, 84, 255),
        (249, 142, 9, 255),
        (252, 255, 164, 255),
    ]
    return pg.ColorMap(positions, colors)


COLORMAPS = {
    'grayscale': create_spectrogram_colormap,
    'viridis': create_viridis_colormap,
    'inferno': create_inferno_colormap,
}

# Formant presets for different voice types
FORMANT_PRESETS = {
    'male': {'max_formant': 5000, 'num_formants': 5},
    'female': {'max_formant': 5500, 'num_formants': 5},
    'child': {'max_formant': 8000, 'num_formants': 5},
}


class PlayButtonItem(QGraphicsItem):
    """Play button triangle drawn in pixel coordinates, matching annotation editor style."""

    # Button size in pixels
    WIDTH = 12
    HEIGHT = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hovered = False
        self._color = QColor(0, 120, 0, 230)
        self._hover_color = QColor(0, 180, 0, 255)
        self._border_color = QColor(0, 80, 0, 255)
        self.setZValue(2000)
        self.hide()

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, self.WIDTH, self.HEIGHT)

    def paint(self, painter, option, widget=None):
        # Draw right-pointing triangle, same style as annotation editor
        triangle = QPolygonF([
            QPointF(0, 0),                          # Top left
            QPointF(0, self.HEIGHT),                # Bottom left
            QPointF(self.WIDTH, self.HEIGHT / 2),  # Right point
        ])

        if self._hovered:
            painter.setBrush(self._hover_color)
        else:
            painter.setBrush(self._color)
        painter.setPen(pg.mkPen(color=self._border_color, width=1))
        painter.drawPolygon(triangle)

    def set_hovered(self, hovered: bool):
        if self._hovered != hovered:
            self._hovered = hovered
            self.update()

    def contains(self, point: QPointF) -> bool:
        return self.boundingRect().contains(point)


class DataPointItem(QGraphicsItem):
    """Visual representation of a data collection point.

    Displays as a vertical line spanning the frequency range with a
    circle marker at the clicked frequency position. The color changes
    when hovered.
    """

    def __init__(self, data_point: DataPoint, view_box, freq_range: tuple[float, float], parent=None):
        super().__init__(parent)
        self._data_point = data_point
        self._view_box = view_box
        self._freq_start, self._freq_end = freq_range
        self._hovered = False

        colors = config['colors']
        self._color = QColor(*colors['data_point'][:4])
        self._hover_color = QColor(*colors['data_point_hover'][:4])
        self._line_width = colors['data_point_line_width']
        self._marker_size = colors['data_point_marker_size']

        self.setZValue(1500)  # Above spectrogram, below cursor
        self.setAcceptHoverEvents(True)

    @property
    def data_point(self) -> DataPoint:
        return self._data_point

    @property
    def point_id(self) -> int:
        return self._data_point.id

    def update_freq_range(self, freq_start: float, freq_end: float):
        """Update the frequency range for proper positioning."""
        self._freq_start = freq_start
        self._freq_end = freq_end
        self.prepareGeometryChange()
        self.update()

    def boundingRect(self) -> QRectF:
        # Return a rect in scene coordinates that covers the line and marker
        # The line spans the full frequency range at a specific time
        time = self._data_point.time
        # Add some padding for the marker
        marker_padding = 0.02  # In time units
        return QRectF(
            time - marker_padding,
            self._freq_start,
            marker_padding * 2,
            self._freq_end - self._freq_start
        )

    def paint(self, painter, option, widget=None):
        time = self._data_point.time
        freq = self._data_point.frequency

        color = self._hover_color if self._hovered else self._color
        pen = pg.mkPen(color=color, width=self._line_width)
        painter.setPen(pen)

        # Draw vertical line spanning full frequency range
        painter.drawLine(
            QPointF(time, self._freq_start),
            QPointF(time, self._freq_end)
        )

        # Draw circle marker at the frequency position
        brush = pg.mkBrush(color)
        painter.setBrush(brush)

        # Calculate marker size in data coordinates
        # We need to convert pixel size to data coordinates
        view_rect = self._view_box.viewRect()
        if view_rect.width() > 0 and view_rect.height() > 0:
            # Get view size in pixels
            view_size = self._view_box.size()
            if view_size.width() > 0 and view_size.height() > 0:
                # Convert pixel size to data coordinates
                x_scale = view_rect.width() / view_size.width()
                y_scale = view_rect.height() / view_size.height()
                marker_x_radius = self._marker_size * x_scale / 2
                marker_y_radius = self._marker_size * y_scale / 2
            else:
                marker_x_radius = 0.01
                marker_y_radius = 50
        else:
            marker_x_radius = 0.01
            marker_y_radius = 50

        painter.drawEllipse(
            QPointF(time, freq),
            marker_x_radius,
            marker_y_radius
        )

    def set_hovered(self, hovered: bool):
        if self._hovered != hovered:
            self._hovered = hovered
            self.update()

    def set_position(self, time: float, frequency: float):
        """Update the point's position."""
        self._data_point.time = time
        self._data_point.frequency = frequency
        self.prepareGeometryChange()
        self.update()

    def contains_point(self, time: float, freq: float, time_tol: float = 0.02, freq_tol: float = 100) -> bool:
        """Check if a position is close to this data point."""
        return (
            abs(time - self._data_point.time) <= time_tol and
            abs(freq - self._data_point.frequency) <= freq_tol
        )


class SpectrogramWidget(pg.GraphicsLayoutWidget):
    """Widget for displaying spectrogram with acoustic overlays."""

    # Signals
    time_range_changed = pyqtSignal(float, float)
    cursor_moved = pyqtSignal(float)
    selection_changed = pyqtSignal(float, float)
    selection_clicked = pyqtSignal()  # emitted when user clicks inside selection

    # Data point signals
    point_added = pyqtSignal(object)  # DataPoint
    point_removed = pyqtSignal(object)  # DataPoint
    point_moved = pyqtSignal(object)  # DataPoint
    # New features or a different set of visible overlays (review mode
    # records Ozen's values when either changes)
    display_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

        # Enable keyboard focus for Ctrl+C shortcut
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._spectrogram_data: np.ndarray | None = None
        self._times: np.ndarray | None = None
        self._frequencies: np.ndarray | None = None
        self._freq_start: float = 0.0  # Start of frequency range
        self._freq_end: float = 5000.0  # End of frequency range
        self._features: AcousticFeatures | None = None
        self._cursor_time: float = 0.0
        self._duration: float = 0.0  # Full audio duration (for pan/zoom limits)
        self._spectrogram_time_range: tuple[float, float] | None = None  # Time range of current spectrogram
        self._show_placeholder: bool = False  # Whether to show placeholder instead of spectrogram
        self._placeholder_message: str = ""  # Message to show in placeholder
        self._is_dragging: bool = False
        self._selection_start: float | None = None
        self._selection_end: float | None = None
        self._click_start_pos: float | None = None
        self._play_button_hovered: bool = False

        # Track visibility, one entry per overlay in the registry
        # (ozen/visualization/overlays.json).
        self._track_visibility = overlay_registry.default_visible()

        # Data collection points
        self._data_points = DataPointCollection()
        self._data_point_items: dict[int, DataPointItem] = {}  # point_id -> item
        self._hovered_point_id: int | None = None
        self._selected_point_id: int | None = None  # Persists when clicked
        self._dragging_point_id: int | None = None
        self._drag_start_pos: tuple[float, float] | None = None

        # Callback to get annotation intervals at a time position
        self._annotation_provider: callable | None = None
        # Tier names in canonical order; used for Ctrl+C column headers.
        self._tier_names: list[str] = []

        # When vowel-only display mode is active, MainWindow pushes the
        # its measured rows here via set_vowel_rows().  Ctrl+C
        # then copies these instead of the user's data_points — the
        # user explicitly asked that data points be ignored when vowel
        # rows are available.
        self._vowel_rows: list[dict] | None = None
        self._vowel_settings: dict | None = None

        self._setup_layout()
        self._setup_spectrogram()
        self._setup_pitch_axis()
        self._setup_overlays()
        self._setup_selection()
        self._setup_cursor()
        self._setup_tooltip()

    def _setup_tooltip(self):
        """Setup tooltip for showing acoustic values."""
        self.setMouseTracking(True)
        # Create a text item for displaying values (more visible than tooltip)
        self._info_label = pg.TextItem(
            text="",
            color=(0, 0, 0),
            anchor=(0, 0),
            fill=pg.mkBrush(255, 255, 255, 200)
        )
        font_name = config['fonts']['monospace']
        font_size = config['fonts']['monospace_size']
        if font_name:
            font = QFont(font_name, font_size)
        else:
            font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
            font.setPointSize(font_size)
        self._info_label.setFont(font)
        self._info_label.hide()
        self._plot.addItem(self._info_label)

    def _setup_layout(self):
        """Setup the graphics layout (Praat-like white background)."""
        self.setBackground('w')

        # Create the main plot
        self._plot = self.addPlot(row=0, col=0)
        self._plot.setLabel('left', 'Frequency', units='Hz')
        self._plot.setLabel('bottom', 'Time', units='s')
        self._plot.showGrid(x=True, y=False, alpha=0.2)

        # Set fixed Y-axis width for alignment with waveform
        self._plot.getAxis('left').setWidth(70)

        # Disable default mouse drag (we handle selection ourselves)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.vb.setDefaultPadding(0)
        # Hide the autorange "A" button
        self._plot.hideButtons()

        # Connect view range changes
        self._plot.sigXRangeChanged.connect(self._on_x_range_changed)

    def _setup_pitch_axis(self):
        """Setup pitch display (on main plot, scaled to frequency range)."""
        # Pitch range from config
        self._pitch_min = float(config['pitch']['display_floor'])
        self._pitch_max = float(config['pitch']['display_ceiling'])

        # Use the plot's built-in right axis for pitch scale
        self._plot.showAxis('right')
        self._pitch_axis = self._plot.getAxis('right')
        self._pitch_axis.setLabel('Pitch (Hz)', color='#0000C8')
        self._pitch_axis.setWidth(70)
        self._pitch_axis.setPen(pg.mkPen(color=(0, 0, 200)))
        self._pitch_axis.setTextPen(pg.mkPen(color=(0, 0, 200)))

    def _setup_spectrogram(self):
        """Setup the spectrogram image item."""
        self._spectrogram_img = pg.ImageItem()
        self._plot.addItem(self._spectrogram_img)

        # Use grayscale by default (Praat-like)
        cmap = create_spectrogram_colormap()
        self._spectrogram_img.setLookupTable(cmap.getLookupTable())

        # Placeholder text item for when view is too wide
        # Use pyqtgraph TextItem rendered on the plot for proper integration
        self._placeholder_text = pg.TextItem(
            text="",
            color=(80, 80, 80),
            anchor=(0.5, 0.5),  # Center the text
            fill=pg.mkBrush(255, 255, 255, 220)
        )
        font = QFont()
        font.setPointSize(14)
        font.setBold(True)
        self._placeholder_text.setFont(font)
        self._placeholder_text.setZValue(500)  # Above spectrogram, below cursor
        self._placeholder_text.hide()
        self._plot.addItem(self._placeholder_text)

    def _setup_selection(self):
        """Setup selection region and play button."""
        colors = config['colors']
        self._selection_region = pg.LinearRegionItem(
            values=[0, 0],
            brush=pg.mkBrush(*colors['selection_fill']),
            pen=pg.mkPen(color=colors['selection_border'][:3], width=colors['selection_border_width']),
            movable=True
        )
        self._selection_region.hide()
        self._selection_region.sigRegionChanged.connect(self._on_selection_changed)
        self._plot.addItem(self._selection_region)

        # Play button (triangle) - appears on selection, lower left corner
        # Uses custom QGraphicsItem for pixel-perfect rendering like annotation editor
        self._play_button = PlayButtonItem()
        self._plot.scene().addItem(self._play_button)

    def _setup_overlays(self):
        """Setup overlay plot items with colors from config."""
        colors = config['colors']

        # Pitch track - scaled to frequency range for display
        # Use connect='finite' to break line at NaN (unvoiced) values
        self._pitch_curve = pg.PlotCurveItem(
            pen=pg.mkPen(color=colors['pitch'][:3], width=colors['pitch_width']),
            connect='finite',
            name='Pitch'
        )
        self._plot.addItem(self._pitch_curve)

        # Formants - color fades based on bandwidth (narrow=red, wide=pink)
        self._formant_items = {}
        formant_size = colors['formant_size']

        for formant_key in ['F1', 'F2', 'F3', 'F4']:
            scatter = pg.ScatterPlotItem(
                pen=None,
                brush=pg.mkBrush(*colors['formant']),
                size=formant_size,
                name=formant_key
            )
            self._plot.addItem(scatter)
            self._formant_items[formant_key] = {'scatter': scatter, 'size': formant_size}

        # Every other overlay comes from the registry.  One plot item per
        # overlay: a curve, a scatter (several Hz-valued fields), or
        # "curves" — one line per field (solid, dashed, dotted), e.g. B1-B3.
        # A "curves" overlay's extra lines live in ``_overlay_lines``; the
        # first line is the ``_overlay_items`` entry (and legend sample).
        self._overlay_items: dict[str, pg.GraphicsObject] = {}
        self._overlay_lines: dict[str, list[pg.PlotCurveItem]] = {}
        line_styles = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine)
        for spec in overlay_registry.all_overlays():
            if spec.kind in ('pitch', 'formants'):
                continue
            color = spec.pen_color()
            if spec.kind == 'scatter':
                item = pg.ScatterPlotItem(
                    pen=None, brush=pg.mkBrush(*color, 200),
                    size=max(3, int(formant_size * 0.6)), name=spec.label)
            elif spec.kind == 'curves':
                lines = [pg.PlotCurveItem(
                    pen=pg.mkPen(color=color, width=spec.pen_width(),
                                 style=line_styles[i % len(line_styles)]),
                    connect='finite') for i in range(len(spec.fields))]
                for extra_line in lines[1:]:
                    extra_line.hide()
                    self._plot.addItem(extra_line)
                self._overlay_lines[spec.key] = lines
                item = lines[0]
            else:
                style = Qt.PenStyle.DashLine if spec.dashed else Qt.PenStyle.SolidLine
                item = pg.PlotCurveItem(
                    pen=pg.mkPen(color=color, width=spec.pen_width(), style=style),
                    connect='finite', name=spec.label)
            item.hide()
            self._plot.addItem(item)
            self._overlay_items[spec.key] = item

        # Legend for the extra overlays: they have no axis of their own,
        # so each entry names the overlay and the range it is drawn over.
        self._overlay_legend = pg.LegendItem(
            offset=(8, 8), labelTextSize='8pt', labelTextColor=(30, 30, 30),
            brush=pg.mkBrush(255, 255, 255, 190),
            pen=pg.mkPen(180, 180, 180))
        self._overlay_legend.setParentItem(self._plot.vb)
        self._overlay_legend.hide()
        self._legend_keys: tuple = ()
        self._legend_has_entries = False
        # The hover info box takes the legend's corner when the cursor is
        # on the right-hand side (so it doesn't sit over what you're
        # pointing at); the legend steps aside meanwhile.
        self._legend_yielded = False

        # Review mode: the open row's table values, a hollow diamond each
        # (dark outline under the overlay's colour) with the column name.
        self._reference_marks: list = []
        self._ref_outline = pg.ScatterPlotItem(
            symbol='d', size=14, brush=None, pen=pg.mkPen(0, 0, 0, 180, width=3.5))
        self._ref_scatter = pg.ScatterPlotItem(symbol='d', size=14, brush=None)
        self._ref_labels: list[pg.TextItem] = []
        for item in (self._ref_outline, self._ref_scatter):
            item.setZValue(900)
            self._plot.addItem(item)

    def _setup_cursor(self):
        """Setup playback cursor."""
        colors = config['colors']
        self._cursor_line = pg.InfiniteLine(
            pos=0,
            angle=90,
            pen=pg.mkPen(color=colors['cursor'][:3], width=colors['cursor_width']),
            movable=False
        )
        self._cursor_line.setZValue(1000)  # Ensure cursor is always on top
        self._plot.addItem(self._cursor_line)

    def set_audio_duration(self, duration: float, max_frequency: float = 5000.0):
        """Set the full audio duration and frequency range.

        This should be called when loading a new audio file, before
        setting any spectrogram data. Sets up the view ranges properly
        so placeholders display correctly.

        Args:
            duration: Full audio duration in seconds
            max_frequency: Maximum frequency for Y axis (Hz)
        """
        self._duration = duration
        self._freq_start = 0.0
        self._freq_end = max_frequency
        self._features = None   # the previous file's
        self._spectrogram_time_range = None
        self._show_placeholder = False
        self._spectrogram_data = None
        self._times = None
        self._frequencies = None
        self._spectrogram_img.hide()
        self._placeholder_text.hide()
        self._plot.setYRange(0, max_frequency, padding=0)
        self._plot.setXRange(0, duration, padding=0)

    def set_spectrogram(
        self,
        times: np.ndarray,
        frequencies: np.ndarray,
        spectrogram_db: np.ndarray
    ):
        """Set the spectrogram data."""
        old_range = (None if self._frequencies is None
                     else (self._freq_start, self._freq_end))
        self._times = times
        self._frequencies = frequencies
        self._spectrogram_data = spectrogram_db

        # Store spectrogram time range (may be partial)
        t_start = times[0] if len(times) > 0 else 0
        t_end = times[-1] if len(times) > 0 else 0
        self._spectrogram_time_range = (t_start, t_end)

        # Normalize to 0-1 range for colormap
        data_min = np.min(spectrogram_db)
        data_max = np.max(spectrogram_db)
        normalized = (spectrogram_db - data_min) / (data_max - data_min + 1e-10)

        self._spectrogram_img.setImage(normalized.T)

        # Set transform to position spectrogram at correct time/frequency
        f_start = frequencies[0] if len(frequencies) > 0 else 0
        f_end = frequencies[-1] if len(frequencies) > 0 else 5000

        # Store frequency range for pitch scaling
        self._freq_start = f_start
        self._freq_end = f_end

        # Scale factors for the image
        t_scale = (t_end - t_start) / max(len(times), 1)
        f_scale = (f_end - f_start) / max(len(frequencies), 1)

        transform = QTransform()
        transform.translate(t_start, f_start)
        transform.scale(t_scale, f_scale)
        self._spectrogram_img.setTransform(transform)

        # Set Y range for frequency axis (this doesn't trigger time_range_changed)
        self._plot.setYRange(f_start, f_end, padding=0)

        # NOTE: Do NOT set X range here - it triggers time_range_changed signal
        # which causes sync loops. The caller is responsible for view range.

        # Hide placeholder and show spectrogram
        self._show_placeholder = False
        self._placeholder_text.hide()
        self._spectrogram_img.show()

        # Overlays are scaled to the frequency axis, and pitch waits for it:
        # features that arrived first (short files) are drawn now.
        if (f_start, f_end) != old_range:
            self._update_overlays()

    def show_placeholder(self, message: str):
        """Show a placeholder message instead of the spectrogram.

        Args:
            message: Text to display (e.g., "Zoom in for spectrogram")
        """
        self._show_placeholder = True
        self._placeholder_message = message
        self._placeholder_text.setText(message)
        self._update_placeholder_position()
        self._placeholder_text.show()
        self._spectrogram_img.hide()
        # Clear spectrogram data so has_spectrogram() returns False
        self._spectrogram_data = None
        self._spectrogram_time_range = None

    def clear_spectrogram(self):
        """Clear the spectrogram image (but keep axes/range intact)."""
        self._spectrogram_img.hide()
        self._spectrogram_data = None
        self._times = None
        self._frequencies = None
        self._spectrogram_time_range = None

    def has_spectrogram(self) -> bool:
        """Check if a spectrogram is currently displayed."""
        return self._spectrogram_data is not None and not self._show_placeholder

    def get_spectrogram_time_range(self) -> tuple[float, float] | None:
        """Get the time range of the currently computed spectrogram.

        Returns:
            Tuple of (start_time, end_time) or None if no spectrogram
        """
        return self._spectrogram_time_range

    def _update_pitch_axis_ticks(self):
        """Update the right axis to show pitch values on a logarithmic scale.

        Pitch perception is logarithmic - equal musical intervals (like octaves)
        should have equal visual spacing. This function positions tick marks
        using log scaling so that:
          - 100 Hz to 200 Hz (one octave) takes the same visual space as
          - 200 Hz to 400 Hz (another octave)

        Without log scaling, low frequencies (100-150 Hz range common in male
        speech) would be squeezed into a tiny visual band, making pitch
        variations hard to see.
        """
        # Create tick values at nice pitch intervals based on range
        p_min = self._pitch_min
        p_max = self._pitch_max
        # Generate ticks at musically meaningful intervals
        pitch_ticks = [t for t in [50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800]
                       if p_min <= t <= p_max]

        # Convert pitch values to frequency axis positions using LOG SCALE
        # Formula: position = (log(pitch) - log(min)) / (log(max) - log(min)) * range
        f_start = self._freq_start
        f_end = self._freq_end
        freq_range = f_end - f_start
        log_p_min = np.log(p_min)
        log_p_max = np.log(p_max)
        log_range = log_p_max - log_p_min

        ticks = []
        for pitch in pitch_ticks:
            if p_min <= pitch <= p_max:
                # Map pitch to frequency axis using log scale
                freq_pos = (np.log(pitch) - log_p_min) / log_range * freq_range + f_start
                ticks.append((freq_pos, str(int(pitch))))

        self._pitch_axis.setTicks([ticks])

    def set_features(self, features: AcousticFeatures):
        """Set acoustic features for overlay display."""
        self._features = features
        self._update_overlays()
        self.display_changed.emit()

    def get_features(self) -> AcousticFeatures | None:
        return self._features

    def visible_overlays(self) -> dict[str, bool]:
        return dict(self._track_visibility)

    def set_reference_marks(self, marks: list[tuple[float, float, str, str]]):
        """Review mode: draw table values as ``(time, value, overlay key, label)``."""
        self._reference_marks = list(marks)
        self._draw_reference_marks()

    def _draw_reference_marks(self):
        for label in self._ref_labels:
            self._plot.removeItem(label)
        self._ref_labels = []
        xs, ys, pens = [], [], []
        f_start, f_end = self._freq_start, self._freq_end
        for time, value, key, text in self._reference_marks:
            try:
                spec = overlay_registry.get(key)
            except KeyError:
                continue
            # Off the overlay's scale: pin to the edge and say so, rather
            # than let it pass for the edge value (to_screen clips)
            if spec.scale == 'hz':
                lo, hi = f_start, f_end
            elif spec.scale == 'log_pitch':
                lo, hi = self._pitch_min, self._pitch_max
            else:
                lo, hi = spec.lo, spec.hi
            if not np.isfinite(value) or (spec.scale == 'log_pitch' and value <= 0):
                continue
            if value > hi or value < lo:
                text = f"{text} {value:g} {'▲' if value > hi else '▼'}"
            y = float(spec.to_screen(np.array([min(max(value, lo), hi)]), f_start, f_end,
                                     (self._pitch_min, self._pitch_max))[0])
            if not np.isfinite(y):
                continue
            color = spec.pen_color()
            xs.append(time)
            ys.append(y)
            pens.append(pg.mkPen(*color, width=1.8))
            label = pg.TextItem(text, color=color, anchor=(-0.25, 0.5))
            label.setPos(time, y)
            label.setZValue(901)
            self._plot.addItem(label)
            self._ref_labels.append(label)
        self._ref_outline.setData(xs, ys)
        self._ref_scatter.setData(xs, ys, pen=pens)

    def _update_overlays(self):
        """Update overlay plots with current feature data."""
        if self._features is None:
            return

        f = self._features

        # =====================================================================
        # Pitch overlay - displayed on LOG SCALE for perceptual uniformity
        # =====================================================================
        # Pitch (fundamental frequency, F0) is displayed with logarithmic scaling
        # because human pitch perception is logarithmic. This means:
        #   - An octave (2:1 ratio) always looks the same height on screen
        #   - Male speech (~100-150 Hz) and female speech (~200-300 Hz) are
        #     equally visible, rather than male speech being squashed at bottom
        #
        # NaN values are preserved so connect='finite' breaks the line at
        # unvoiced frames (pauses, unvoiced consonants).
        if self._track_visibility['pitch'] and self._frequencies is not None:
            if len(f.f0) > 0:
                # Pitch display range from config (e.g., 50-400 Hz)
                p_min = self._pitch_min
                p_max = self._pitch_max

                # Map to the frequency axis range for display
                f_start = self._freq_start
                f_end = self._freq_end
                freq_range = f_end - f_start

                # Apply log scaling: position = (log(f0) - log(min)) / (log(max) - log(min))
                # This maps pitch values to screen positions logarithmically
                log_p_min = np.log(p_min)
                log_p_max = np.log(p_max)
                log_range = log_p_max - log_p_min
                # Suppress warnings for log(NaN) - result is NaN which is what we want
                with np.errstate(invalid='ignore'):
                    scaled_pitch = (np.log(f.f0) - log_p_min) / log_range * freq_range + f_start
                # Clip valid values to display range (NaN stays NaN)
                scaled_pitch = np.clip(scaled_pitch, f_start, f_end)

                self._pitch_curve.setData(f.times, scaled_pitch)

                # Update right axis tick labels to match log scale positions
                self._update_pitch_axis_ticks()
            self._pitch_curve.show()
        else:
            self._pitch_curve.hide()

        # Formants with bandwidth-based coloring (higher bandwidth = more pink/white)
        if self._track_visibility['formants']:
            bw_keys = {'F1': 'B1', 'F2': 'B2', 'F3': 'B3', 'F4': 'B4'}
            # Bandwidth thresholds for color scaling
            bw_min = 50   # Below this = full red
            bw_max = 400  # Above this = full pink/white

            for formant_key, items in self._formant_items.items():
                formant_vals = f.formants[formant_key]
                valid = ~np.isnan(formant_vals)

                if np.any(valid):
                    times_valid = f.times[valid]
                    freqs_valid = formant_vals[valid]
                    size = items['size']

                    bw_key = bw_keys.get(formant_key)
                    if bw_key and bw_key in f.bandwidths:
                        bw_vals = f.bandwidths[bw_key][valid]
                        bw_vals = np.nan_to_num(bw_vals, nan=bw_max)

                        # Quantise the red→pink gradient to
                        # ``_FORMANT_BW_LEVELS`` pre-built brushes and
                        # index into them.  See the module-level
                        # comment for why this beats per-point
                        # ``pg.mkBrush`` (8x–20x faster per render).
                        t = np.clip((bw_vals - bw_min) / (bw_max - bw_min), 0, 1)
                        level_idx = (t * (_FORMANT_BW_LEVELS - 1)).astype(int)
                        brushes = [_FORMANT_BW_BRUSHES[i] for i in level_idx]
                        items['scatter'].setData(times_valid, freqs_valid, size=size, brush=brushes)
                    else:
                        # No bandwidth info - use default red
                        items['scatter'].setData(times_valid, freqs_valid, size=size)
                else:
                    # All-NaN: explicitly clear the scatter.  Without
                    # this, pyqtgraph keeps the previous render's
                    # points painted — visible as stale "formants on
                    # non-vowels" when blanking the dense formants
                    # before the vowel overlay writes sparse rows.
                    items['scatter'].setData([], [])

                items['scatter'].show()
        else:
            for items in self._formant_items.values():
                items['scatter'].hide()

        self._update_registry_overlays(f)
        self._draw_reference_marks()

    def _update_registry_overlays(self, f: AcousticFeatures):
        """Draw every registry overlay other than pitch and formants."""
        f_start, f_end = self._freq_start, self._freq_end
        pitch_range = (self._pitch_min, self._pitch_max)
        shown: list = []
        for spec in overlay_registry.all_overlays():
            item = self._overlay_items.get(spec.key)
            if item is None:
                continue
            arrays = spec.arrays(f)
            lines = self._overlay_lines.get(spec.key, [item])
            if (not self._track_visibility.get(spec.key)
                    or self._frequencies is None
                    or any(a is None for a in arrays)):
                for line in lines:
                    line.hide()
                continue
            if spec.kind == 'scatter':
                xs = np.concatenate([f.times] * len(arrays))
                ys = np.concatenate(arrays)
                ok = np.isfinite(ys)
                item.setData(xs[ok], ys[ok])
            elif spec.kind == 'curves':
                for line, arr in zip(lines, spec.drawn(f)):
                    line.setData(f.times, spec.to_screen(arr, f_start, f_end, pitch_range))
                    line.show()
            else:
                # Full arrays, NaN kept: connect='finite' then breaks the
                # line at gaps (unvoiced F0, no fit) instead of drawing
                # straight ramps across them.
                scaled = spec.to_screen(arrays[0], f_start, f_end, pitch_range)
                item.setData(f.times, scaled)
            item.show()
            if not spec.pinned:
                shown.append(spec)
        hidden = [spec for spec in overlay_registry.all_overlays()
                  if spec.needs_method
                  and self._track_visibility.get(spec.key)
                  and not spec.available(f)]
        self._update_overlay_legend(shown, hidden)

    def _update_overlay_legend(self, specs: list, hidden: list = ()):
        keys = (tuple((s.key, s.is_smoothed(self._features)) for s in specs)
                + (('hidden', *(s.key for s in hidden)),))
        if keys == self._legend_keys:
            return
        self._legend_keys = keys
        self._overlay_legend.clear()
        for spec in specs:
            rng = spec.range_text().replace(', bottom to top', '')
            if spec.scale == 'hz':
                rng = 'Hz'
            elif spec.scale == 'log_pitch':
                rng = 'pitch axis'
            label = spec.label + (", smoothed" if spec.is_smoothed(self._features) else "")
            if spec.kind == 'curves':
                styles = ('solid', 'dashed', 'dotted')
                rng = ", ".join(f"{c} {styles[i % 3]}"
                                for i, c in enumerate(spec.columns)) + "; " + rng
            self._overlay_legend.addItem(
                self._overlay_items[spec.key], f"{label}  ({rng})")
        if hidden:
            # A sample-less row: says why chosen overlays aren't drawn.
            note = pg.PlotDataItem(pen=None)
            self._overlay_legend.addItem(
                note, f"<i>{len(hidden)} overlay"
                      f"{'s' if len(hidden) > 1 else ''} hidden (needs Method: "
                      f"{' or '.join(dict.fromkeys(s.method_label for s in hidden))})</i>")
        self._legend_has_entries = bool(specs) or bool(hidden)
        self._apply_legend_visibility()

    def _apply_legend_visibility(self):
        self._overlay_legend.setVisible(
            self._legend_has_entries and not self._legend_yielded)

    def set_track_visible(self, track_name: str, visible: bool):
        """Set visibility of an overlay (a registry key)."""
        if track_name in self._track_visibility:
            self._track_visibility[track_name] = visible
            self._update_overlays()
            self.display_changed.emit()

    def set_colormap(self, name: str):
        """Change the spectrogram colormap."""
        if name in COLORMAPS:
            cmap = COLORMAPS[name]()
            self._spectrogram_img.setLookupTable(cmap.getLookupTable())

    # -------------------------------------------------------------------------
    # Data Collection Points
    # -------------------------------------------------------------------------

    def set_annotation_provider(
        self, provider: callable, tier_names: list[str] | None = None,
    ):
        """Set a callback to get annotation intervals at a time position.

        The callback should accept a time (float) and return a dict mapping
        tier names to interval text at that time.  ``tier_names`` controls
        the column order used when rendering tier lookups in clipboard /
        export output.

        Args:
            provider: Callable[[float], dict[str, str]]
            tier_names: Canonical tier order for column headers
        """
        self._annotation_provider = provider
        if tier_names is not None:
            self._tier_names = list(tier_names)

    def set_vowel_rows(
        self,
        rows: list[dict] | None,
        settings: dict | None = None,
    ):
        """Publish the most recent vowel-mode extraction for Ctrl+C use.

        Called by MainWindow after the vowel-only overlay thread
        completes.  Pass ``(None, None)`` to clear when vowel mode
        turns off or when a fresh overlay is in flight (so Ctrl+C
        doesn't return stale rows).
        """
        self._vowel_rows = rows
        self._vowel_settings = settings

    def get_data_points(self) -> DataPointCollection:
        """Get the data point collection."""
        return self._data_points

    def _add_data_point(self, time: float, frequency: float):
        """Add a data point at the given position."""
        # Get acoustic values at this time
        acoustic_values = self._get_acoustic_values_at_time_raw(time)

        # Add the point to the collection (annotations are looked up at export time)
        point = self._data_points.add_point(
            time=time,
            frequency=frequency,
            acoustic_values=acoustic_values
        )

        # Create visual item
        self._create_data_point_item(point)

        # Emit signal
        self.point_added.emit(point)

    def _remove_data_point(self, point_id: int):
        """Remove a data point by ID."""
        point = self._data_points.remove_point(point_id)
        if point:
            # Remove visual item
            if point_id in self._data_point_items:
                item = self._data_point_items.pop(point_id)
                self._plot.removeItem(item)

            # Emit signal
            self.point_removed.emit(point)

    def _create_data_point_item(self, point: DataPoint):
        """Create a visual item for a data point."""
        item = DataPointItem(
            point,
            self._plot.vb,
            (self._freq_start, self._freq_end)
        )
        self._data_point_items[point.id] = item
        self._plot.addItem(item)

    def _get_data_point_at_position(self, time: float, freq: float) -> DataPoint | None:
        """Find a data point near the given position."""
        # Calculate tolerances based on current view
        view_range = self._plot.viewRange()
        time_range = view_range[0][1] - view_range[0][0]
        freq_range = view_range[1][1] - view_range[1][0]

        # 2% of view range as tolerance
        time_tol = time_range * 0.02
        freq_tol = freq_range * 0.05

        return self._data_points.get_point_at_position(time, freq, time_tol, freq_tol)

    def _update_data_point_hover(self, time: float, freq: float):
        """Update hover state of data points."""
        point = self._get_data_point_at_position(time, freq)
        new_hovered_id = point.id if point else None

        if new_hovered_id != self._hovered_point_id:
            # Update old hovered item
            if self._hovered_point_id is not None and self._hovered_point_id in self._data_point_items:
                self._data_point_items[self._hovered_point_id].set_hovered(False)

            # Update new hovered item
            if new_hovered_id is not None and new_hovered_id in self._data_point_items:
                self._data_point_items[new_hovered_id].set_hovered(True)

            self._hovered_point_id = new_hovered_id

    def undo_data_point(self) -> bool:
        """Undo the last data point action.

        Returns:
            True if an action was undone, False otherwise
        """
        # Get the last action before undoing
        if not self._data_points._undo_stack:
            return False

        action_type, data = self._data_points._undo_stack[-1]

        result = self._data_points.undo()
        if result:
            if action_type == 'add':
                # Point was removed by undo - remove visual
                point = data['point']
                if point.id in self._data_point_items:
                    item = self._data_point_items.pop(point.id)
                    self._plot.removeItem(item)
                self.point_removed.emit(point)

            elif action_type == 'remove':
                # Point was re-added by undo - create visual
                point = data['point']
                self._create_data_point_item(point)
                self.point_added.emit(point)

            elif action_type == 'move':
                # Point was moved back - update visual
                point_id = data['point_id']
                if point_id in self._data_point_items:
                    item = self._data_point_items[point_id]
                    item.set_position(data['old_time'], data['old_frequency'])
                    point = self._data_points.get_point_by_id(point_id)
                    if point:
                        self.point_moved.emit(point)

        return result

    def redo_data_point(self) -> bool:
        """Redo the last undone data point action.

        Returns:
            True if an action was redone, False otherwise
        """
        if not self._data_points._redo_stack:
            return False

        action_type, data = self._data_points._redo_stack[-1]

        result = self._data_points.redo()
        if result:
            if action_type == 'add':
                # The point is back - create its visual
                point = data['point']
                self._create_data_point_item(point)
                self.point_added.emit(point)

            elif action_type == 'remove':
                # Removed again - drop its visual
                point = data['point']
                item = self._data_point_items.pop(point.id, None)
                if item is not None:
                    self._plot.removeItem(item)
                if self._hovered_point_id == point.id:
                    self._hovered_point_id = None
                self.point_removed.emit(point)

            elif action_type == 'move':
                point_id = data['point_id']
                if point_id in self._data_point_items:
                    self._data_point_items[point_id].set_position(
                        data['new_time'], data['new_frequency'])
                point = self._data_points.get_point_by_id(point_id)
                if point:
                    self.point_moved.emit(point)

        return result

    def clear_data_point_redo(self):
        """Forget the undone data point actions (a new action was taken)."""
        self._data_points.clear_redo()

    def clear_data_points(self):
        """Remove all data points."""
        for item in self._data_point_items.values():
            self._plot.removeItem(item)
        self._data_point_items.clear()
        self._data_points.clear()
        self._hovered_point_id = None
        self._dragging_point_id = None

    def apply_cut(self, t1: float, t2: float) -> list[DataPoint]:
        """Cut data points in ``[t1, t2)`` and shift later points left.

        Returns the dropped points so the caller can stash them on the
        global audio undo stack.  Visual items for the dropped points
        are removed; surviving items have their positions refreshed.
        """
        delta = t2 - t1
        dropped = self._data_points.remove_points_in(t1, t2)
        for p in dropped:
            item = self._data_point_items.pop(p.id, None)
            if item is not None:
                self._plot.removeItem(item)
            self.point_removed.emit(p)

        self._data_points.shift_points_after(t1, -delta)
        for p in self._data_points.points:
            item = self._data_point_items.get(p.id)
            if item is not None:
                item.set_position(p.time, p.frequency)
        return dropped

    def apply_paste(self, t: float, clip_duration: float,
                    points: list[tuple[float, float]]) -> list[DataPoint]:
        """Make room for a paste at ``t`` and insert clipboard points.

        ``points`` is the clipboard's ``(rel_time, frequency)`` list.
        Existing points with ``time > t`` shift right by ``clip_duration``;
        clipboard points land at ``t + rel_time``.  Returns the
        newly created points so the caller can record them for undo.
        """
        self._data_points.shift_points_after(t, clip_duration)
        for p in self._data_points.points:
            item = self._data_point_items.get(p.id)
            if item is not None:
                item.set_position(p.time, p.frequency)

        created = self._data_points.insert_points(t, points)
        for p in created:
            self._create_data_point_item(p)
        return created

    def reinsert_dropped_points(self, dropped: list[DataPoint]) -> None:
        """Restore points dropped by a previous ``apply_cut`` (undo path)."""
        if not dropped:
            return
        self._data_points.reinsert_points(dropped)
        for p in dropped:
            self._create_data_point_item(p)

    def _get_acoustic_values_at_time_raw(self, time: float) -> dict:
        """Get raw acoustic values at a time (numeric only, for export)."""
        values = {}

        if self._features is None or self._times is None:
            return values

        f = self._features

        # Find the nearest time index
        time_idx = np.searchsorted(f.times, time)
        if time_idx >= len(f.times):
            time_idx = len(f.times) - 1
        if time_idx > 0 and abs(f.times[time_idx - 1] - time) < abs(f.times[time_idx] - time):
            time_idx -= 1

        # Get values if within reasonable range
        if abs(f.times[time_idx] - time) < 0.05:  # Within 50ms
            values = overlay_registry.values_at(f, time_idx)

        return values

    def set_cursor_position(self, time: float):
        """Set playback cursor position."""
        self._cursor_time = time
        self._cursor_line.setPos(time)
        self.cursor_moved.emit(time)

    def get_view_range(self) -> tuple[float, float]:
        """Get current visible time range."""
        view_range = self._plot.viewRange()
        return (view_range[0][0], view_range[0][1])

    def set_x_range(self, start: float, end: float):
        """Set the visible time range."""
        self._plot.setXRange(start, end, padding=0)

    def set_selection(self, start: float, end: float):
        """Set the selection region."""
        self._selection_start = min(start, end)
        self._selection_end = max(start, end)
        self._selection_region.setRegion([self._selection_start, self._selection_end])
        self._selection_region.show()
        self._update_play_button()

    def clear_selection(self):
        """Clear the selection region."""
        self._selection_start = None
        self._selection_end = None
        self._selection_region.hide()
        self._play_button.hide()

    def _update_play_button(self):
        """Update play button position to lower left of selection."""
        if self._selection_start is None or self._selection_end is None:
            self._play_button.hide()
            return
        # Convert selection start to scene coordinates
        view_box = self._plot.vb
        y_range = self._plot.viewRange()[1]
        # Position at lower left of selection, with small pixel margin
        data_point = QPointF(self._selection_start, y_range[0])
        scene_point = view_box.mapViewToScene(data_point)
        # Add pixel margins (matching annotation editor style)
        margin_x = 6  # pixels from left edge of selection
        margin_y = 4  # pixels from bottom
        self._play_button.setPos(scene_point.x() + margin_x,
                                  scene_point.y() - PlayButtonItem.HEIGHT - margin_y)
        self._play_button.show()

    def _is_over_play_button(self, x: float, y: float) -> bool:
        """Check if data coordinates are over the play button."""
        if not self._play_button.isVisible():
            return False
        # Convert data coords to scene coords
        view_box = self._plot.vb
        scene_point = view_box.mapViewToScene(QPointF(x, y))
        # Check if within button bounds
        btn_rect = self._play_button.sceneBoundingRect()
        return btn_rect.contains(scene_point)

    def get_selection(self) -> tuple[float, float] | None:
        """Get current selection."""
        if self._selection_start is not None and self._selection_end is not None:
            return (self._selection_start, self._selection_end)
        return None

    def _on_x_range_changed(self):
        """Handle view range changes."""
        x_range = self._plot.viewRange()[0]
        self._update_play_button()  # Reposition play button for new view
        self._update_placeholder_position()  # Keep placeholder centered
        self.time_range_changed.emit(x_range[0], x_range[1])

    def _update_placeholder_position(self):
        """Update placeholder text position to center of visible view."""
        if self._show_placeholder or self._placeholder_text.isVisible():
            # Position text at center of visible view in data coordinates
            view_range = self._plot.viewRange()
            x_center = (view_range[0][0] + view_range[0][1]) / 2
            y_center = (view_range[1][0] + view_range[1][1]) / 2
            self._placeholder_text.setPos(x_center, y_center)

    def _on_selection_changed(self):
        """Handle selection region changes."""
        region = self._selection_region.getRegion()
        self._selection_start = region[0]
        self._selection_end = region[1]
        self._update_play_button()
        self.selection_changed.emit(region[0], region[1])

    def mousePressEvent(self, ev):
        """Handle mouse press for selection and data point dragging."""
        if ev.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(ev.position().toPoint())
            view_pos = self._plot.vb.mapSceneToView(scene_pos)
            x, y = view_pos.x(), view_pos.y()
            self._click_start_pos = x

            # Check if clicking on play button
            if self._is_over_play_button(x, y):
                self.selection_clicked.emit()
                ev.accept()
                return

            # Check if clicking on a data point for dragging
            point = self._get_data_point_at_position(x, y)
            if point:
                self._dragging_point_id = point.id
                self._selected_point_id = point.id  # Also select it for Ctrl+C
                self._drag_start_pos = (point.time, point.frequency)
                ev.accept()
                return

            # Start new selection (clicking on empty space)
            self._selected_point_id = None  # Deselect any selected point
            self._selection_start = x
            self._is_dragging = True
            self._selection_region.setRegion([x, x])
            self._selection_region.show()
            ev.accept()
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        """Handle mouse move for selection, cursor tracking, data points, and info display."""
        scene_pos = self.mapToScene(ev.position().toPoint())
        view_pos = self._plot.vb.mapSceneToView(scene_pos)
        x, y = view_pos.x(), view_pos.y()

        # Update cursor position on hover
        if self._duration > 0:
            self._cursor_time = x
            self._cursor_line.setPos(x)
            self.cursor_moved.emit(x)

        # Update info label with acoustic values
        if self._features is not None:
            self._update_info_label(x, y)

        # Update play button hover state
        over_button = self._is_over_play_button(x, y)
        if over_button != self._play_button_hovered:
            self._play_button_hovered = over_button
            self._play_button.set_hovered(over_button)

        # Update data point hover state
        if not self._dragging_point_id:
            self._update_data_point_hover(x, y)

        # Handle data point dragging
        if self._dragging_point_id is not None:
            # Clamp to valid range
            x = max(0, min(self._duration, x))
            y = max(self._freq_start, min(self._freq_end, y))

            # Update visual position
            if self._dragging_point_id in self._data_point_items:
                self._data_point_items[self._dragging_point_id].set_position(x, y)
            ev.accept()
            return

        if self._is_dragging and self._selection_start is not None:
            self._selection_region.setRegion([self._selection_start, x])
            ev.accept()
        else:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        """Handle mouse release for selection and data point dragging."""
        if ev.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(ev.position().toPoint())
            view_pos = self._plot.vb.mapSceneToView(scene_pos)
            x, y = view_pos.x(), view_pos.y()

            # Handle data point drag release
            if self._dragging_point_id is not None:
                # Clamp to valid range
                x = max(0, min(self._duration, x))
                y = max(self._freq_start, min(self._freq_end, y))

                # Move the point in the collection (this adds to undo stack)
                self._data_points.move_point(self._dragging_point_id, x, y)

                # Update acoustic values at new position (annotations looked up at export)
                point = self._data_points.get_point_by_id(self._dragging_point_id)
                if point:
                    point.acoustic_values = self._get_acoustic_values_at_time_raw(x)
                    self.point_moved.emit(point)

                self._dragging_point_id = None
                self._drag_start_pos = None
                ev.accept()
                return

            if self._is_dragging:
                self._selection_end = x
                self._is_dragging = False

                if self._selection_start is None:
                    ev.accept()
                    return

                if abs(self._selection_end - self._selection_start) < 0.005:
                    # Single click - move cursor
                    cursor_pos = self._selection_start
                    self.clear_selection()
                    self.set_cursor_position(cursor_pos)
                else:
                    if self._selection_start > self._selection_end:
                        self._selection_start, self._selection_end = self._selection_end, self._selection_start
                    self._selection_region.setRegion([self._selection_start, self._selection_end])
                    self._update_play_button()
                    self.selection_changed.emit(self._selection_start, self._selection_end)
                ev.accept()
            else:
                super().mouseReleaseEvent(ev)
        else:
            super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        """Handle double-click to add data points."""
        if ev.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(ev.position().toPoint())
            view_pos = self._plot.vb.mapSceneToView(scene_pos)
            x, y = view_pos.x(), view_pos.y()

            # Check if within valid range
            if 0 <= x <= self._duration and self._freq_start <= y <= self._freq_end:
                self._add_data_point(x, y)
                ev.accept()
                return

        super().mouseDoubleClickEvent(ev)

    def contextMenuEvent(self, ev):
        """Handle right-click context menu for data points."""
        scene_pos = self.mapToScene(ev.pos())
        view_pos = self._plot.vb.mapSceneToView(scene_pos)
        x, y = view_pos.x(), view_pos.y()

        # Check if right-clicking on a data point
        point = self._get_data_point_at_position(x, y)
        if point:
            menu = QMenu(self)
            remove_action = menu.addAction("Remove")

            action = menu.exec(ev.globalPos())
            if action == remove_action:
                self._remove_data_point(point.id)
            ev.accept()
            return

        super().contextMenuEvent(ev)

    def wheelEvent(self, ev):
        """Handle scroll wheel: vertical = zoom, horizontal = pan."""
        if self._duration <= 0:
            return

        x_min, x_max = self.get_view_range()
        x_range = x_max - x_min

        delta_x = ev.angleDelta().x()
        delta_y = ev.angleDelta().y()

        # Horizontal scroll = pan only (no zoom)
        if delta_x != 0:
            pan_amount = x_range * 0.05 * (-delta_x / 120.0)
            new_min = x_min + pan_amount
            new_max = x_max + pan_amount

            # Clamp to audio bounds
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
            view_pos = self._plot.vb.mapSceneToView(scene_pos)
            mouse_x = view_pos.x()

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

            # Clamp to audio bounds
            if new_min < 0:
                new_max -= new_min
                new_min = 0
            if new_max > self._duration:
                new_min -= (new_max - self._duration)
                new_max = self._duration
                new_min = max(0, new_min)

            self._plot.setXRange(new_min, new_max, padding=0)

        ev.accept()

    def keyPressEvent(self, ev):
        """Handle keyboard shortcuts."""
        # Ctrl+C or Cmd+C: Copy all data points to clipboard
        if (ev.key() == Qt.Key.Key_C and
            (ev.modifiers() == Qt.KeyboardModifier.ControlModifier or
             ev.modifiers() == Qt.KeyboardModifier.MetaModifier)):
            if self._copy_all_points_to_clipboard():
                ev.accept()
                return

        super().keyPressEvent(ev)

    def _copy_all_points_to_clipboard(self) -> bool:
        """Copy clipboard-friendly TSV of whatever the user is inspecting.

        Two modes, chosen automatically:

        - **Vowel-only mode** (``self._vowel_rows`` populated):
          emit the measured rows — each measurement
          point (20 / 50 / 80 / ``stable``) is a row, with the source
          tier's label and every tier's interval text at the
          measurement time.  User-placed data points (if any) are
          merged in with ``point='point'``.  No "Frequency" column —
          vowel measurements don't have one.

        - **Data-point mode** (the default):  today's columns plus a
          column per tier, filled via ``annotation_provider`` at copy
          time so labels reflect current edits.

        Returns True if anything was copied.
        """
        if self._vowel_rows:
            return self._copy_vowel_rows_to_clipboard()
        return self._copy_data_points_to_clipboard()

    def _copy_data_points_to_clipboard(self) -> bool:
        """Copy the user's data points (the pre-vowel-mode behaviour)."""
        points = self._data_points.points
        if not points:
            return False

        acoustic_columns = overlay_registry.columns_for(
            self._track_visibility, self._features)

        columns = ['Time', 'Frequency', *acoustic_columns, *self._tier_names]

        rows: list[str] = []
        sorted_points = sorted(points, key=lambda p: p.time)
        for point in sorted_points:
            row = [f"{point.time:.4f}", f"{point.frequency:.1f}"]
            for col in acoustic_columns:
                value = point.acoustic_values.get(col, '')
                row.append(str(value) if value else '')
            # Tier labels — query fresh via the provider so edits
            # made after the point was placed are reflected.
            tier_lookup = {}
            if self._annotation_provider is not None:
                try:
                    tier_lookup = self._annotation_provider(point.time) or {}
                except Exception:
                    tier_lookup = {}
            # Fall back to whatever the point captured at add-time.
            for tier_name in self._tier_names:
                row.append(
                    tier_lookup.get(tier_name,
                                    point.annotation_intervals.get(tier_name, ''))
                )
            rows.append('\t'.join(row))

        clipboard_text = '\t'.join(columns) + '\n' + '\n'.join(rows)
        QApplication.clipboard().setText(clipboard_text)
        return True

    def _copy_vowel_rows_to_clipboard(self) -> bool:
        """Copy the most recent vowel-mode measurements + any user points.

        Columns: Time, Label, Point, F1, F2, F3, B1, B2, B3, F0, <tiers>.
        Vowel rows contribute point=20/50/80/stable; user-placed data
        points contribute point='point' and get F1-F3/B1-B3/F0 from
        their ``acoustic_values``.  Output is sorted by time.

        If a selection range is active (i.e. the user has clicked a
        vowel interval or manually drag-selected), rows are scoped to
        that range — so Ctrl+C returns just the selected vowel's
        measurements rather than every vowel in the visible view.
        No selection → copy everything (behaves like "export all").
        """
        vowel_rows = self._vowel_rows or []
        data_pts = self._data_points.points

        # Scope to the active selection, if any.  Small epsilon so a
        # vowel whose boundary lands exactly on the selection edge
        # isn't excluded by float-rounding.
        selection = self.get_selection()
        if selection is not None:
            sstart, send = selection
            eps = 1e-6
            def _in_range(t: float) -> bool:
                return (sstart - eps) <= t <= (send + eps)
            scoped_rows = []
            for r in vowel_rows:
                t = r.get('time')
                try:
                    if t not in (None, '') and _in_range(float(t)):
                        scoped_rows.append(r)
                except (TypeError, ValueError):
                    pass
            vowel_rows = scoped_rows
            data_pts = [p for p in data_pts if _in_range(p.time)]

        if not vowel_rows and not data_pts:
            return False

        columns = (
            ['Time', 'Label', 'Point',
             'F1', 'F2', 'F3', 'B1', 'B2', 'B3', 'F0']
            + list(self._tier_names)
        )

        def _tier_cells(time: float, fallback: dict | None = None) -> list[str]:
            lookup: dict[str, str] = {}
            if self._annotation_provider is not None:
                try:
                    lookup = self._annotation_provider(time) or {}
                except Exception:
                    lookup = {}
            fallback = fallback or {}
            return [
                lookup.get(n, fallback.get(n, '')) for n in self._tier_names
            ]

        def _fmt(v):
            if v in (None, ''):
                return ''
            return str(v)

        merged: list[tuple[float, list[str]]] = []

        # Vowel-extraction rows
        for r in vowel_rows:
            t = r.get('time')
            if t in (None, ''):
                continue
            try:
                t_f = float(t)
            except (TypeError, ValueError):
                continue
            row = [
                f"{t_f:.4f}",
                _fmt(r.get('label')),
                _fmt(r.get('point')),
                _fmt(r.get('F1')), _fmt(r.get('F2')), _fmt(r.get('F3')),
                _fmt(r.get('B1')), _fmt(r.get('B2')), _fmt(r.get('B3')),
                _fmt(r.get('F0')),
            ]
            row.extend(_tier_cells(t_f))
            merged.append((t_f, row))

        # User-placed data points, if any — marked with Point='point'
        for p in data_pts:
            t_f = p.time
            av = p.acoustic_values or {}
            row = [
                f"{t_f:.4f}",
                # Label comes from whichever tier the user has
                # designated as the vowel tier, if set.
                (_fmt((self._annotation_provider(t_f) or {}).get(
                    (self._vowel_settings or {}).get('tier', '')))
                 if self._annotation_provider else ''),
                'point',
                _fmt(av.get('F1')), _fmt(av.get('F2')), _fmt(av.get('F3')),
                _fmt(av.get('B1')), _fmt(av.get('B2')), _fmt(av.get('B3')),
                _fmt(av.get('Pitch') or av.get('F0')),
            ]
            row.extend(_tier_cells(t_f, p.annotation_intervals))
            merged.append((t_f, row))

        merged.sort(key=lambda pair: pair[0])
        body = '\n'.join('\t'.join(r) for _, r in merged)
        clipboard_text = '\t'.join(columns) + '\n' + body
        QApplication.clipboard().setText(clipboard_text)
        return True

    def _get_acoustic_values_at_time(self, time: float) -> dict:
        """Get acoustic feature values at a specific time."""
        values = {}

        if self._features is None or self._times is None:
            return values

        f = self._features

        # Find the nearest time index
        time_idx = np.searchsorted(f.times, time)
        if time_idx >= len(f.times):
            time_idx = len(f.times) - 1
        if time_idx > 0 and abs(f.times[time_idx - 1] - time) < abs(f.times[time_idx] - time):
            time_idx -= 1

        if abs(f.times[time_idx] - time) >= 0.05:  # Within 50ms only
            return values

        # Every praatfan measure (as always), plus a plugin method's ones
        # the user has switched on.  Those marked beside_formants (standard
        # errors) go on the formant lines themselves, after the bandwidth.
        # The hover box reports the frame's own (raw) values; smoothed ones
        # are what the lines draw.
        beside: dict[str, list[str]] = {}
        for spec in overlay_registry.all_overlays():
            if not spec.beside_formants or not self._track_visibility.get(spec.key):
                continue
            raw = [overlay_registry._field(f, fld) for fld in spec.fields]
            for col, arr in zip(spec.columns, raw):
                if arr is not None and time_idx < len(arr) and np.isfinite(arr[time_idx]):
                    beside.setdefault('F' + col.rsplit('F', 1)[-1], []).append(
                        f"{spec.beside_formants}:{arr[time_idx]:.{spec.decimals}f}")
        for spec in overlay_registry.all_overlays():
            if spec.needs_method and not self._track_visibility.get(spec.key):
                continue
            if spec.beside_formants or spec.key == 'bandwidths':
                continue    # already on the formant lines (se:, bw:)
            arrays = spec.arrays(f)
            if any(a is None or time_idx >= len(a) for a in arrays):
                continue
            unit = f" {spec.unit}" if spec.unit else ""
            if spec.kind == 'formants':
                for col, arr in zip(spec.columns, arrays):
                    v = arr[time_idx]
                    if not np.isfinite(v):
                        continue
                    extras = []
                    bw = f.bandwidths.get('B' + col[1:])
                    if bw is not None and np.isfinite(bw[time_idx]):
                        extras.append(f"bw:{bw[time_idx]:.0f}")
                    extras.extend(beside.get(col, ()))
                    values[col] = f"{v:.0f} Hz" + (f" ({', '.join(extras)})" if extras else "")
                continue
            vals = [a[time_idx] for a in arrays]
            if not any(np.isfinite(v) for v in vals):
                continue
            nums = " / ".join(f"{v:.{spec.decimals}f}" if np.isfinite(v) else "–"
                              for v in vals)
            values[spec.label] = nums + unit

        return values

    def _update_info_label(self, time: float, freq: float):
        """Update the info label with acoustic values."""
        # Hide if outside valid frequency range
        if freq < self._freq_start or freq > self._freq_end:
            self._info_label.hide()
            self._set_legend_yielded(False)
            return

        lines = [f"Time: {time:.3f}s", f"Freq: {freq:.0f} Hz"]

        values = self._get_acoustic_values_at_time(time)
        for key, val in values.items():
            lines.append(f"{key}: {val}")

        if len(lines) > 2:  # Only show if we have acoustic data
            self._info_label.setText("\n".join(lines))
            # Top-right of the view — unless the cursor is on the right-hand
            # side, where the box would cover what's being pointed at: then
            # top-left, in the legend's place (the legend steps aside).
            (x_min, x_max), (_, y_max) = self._plot.viewRange()
            on_right = time > x_min + 0.5 * (x_max - x_min)
            if on_right:
                self._info_label.setPos(x_min, y_max)
                self._info_label.setAnchor((0, 0))  # Left-top anchor
            else:
                self._info_label.setPos(x_max, y_max)
                self._info_label.setAnchor((1, 0))  # Right-top anchor
            self._set_legend_yielded(on_right)
            self._info_label.show()
        else:
            self._info_label.hide()
            self._set_legend_yielded(False)

    def _set_legend_yielded(self, yielded: bool):
        if yielded != self._legend_yielded:
            self._legend_yielded = yielded
            self._apply_legend_visibility()

    def enterEvent(self, ev):
        """Grab focus when mouse enters for keyboard shortcuts."""
        self.setFocus()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        """Hide info label when mouse leaves widget."""
        self._info_label.hide()
        self._set_legend_yielded(False)
        super().leaveEvent(ev)

    def resizeEvent(self, ev):
        """Handle resize to keep placeholder centered."""
        super().resizeEvent(ev)
        # Check attribute exists (resizeEvent can be called during __init__)
        if getattr(self, '_show_placeholder', False):
            self._update_placeholder_position()
