"""
Display mirror for presenting on a second screen.

``MirrorWindow`` shows the waveform, spectrogram and annotation tiers on
another screen (typically a projector already owned by pdfpc) while the
user keeps working in the main window.

It does not copy pixels: each mirror pane is a plain ``QGraphicsView`` on
the *same* ``QGraphicsScene`` as the corresponding display widget.  Qt
repaints every view of a scene whenever an item changes, so the playback
cursor, selections, pans/zooms, overlays, data points and tier edits all
appear on the projector with no extra computation, rendered as vectors at
the projector's resolution.

Two things the mirror relies on:

* The mirror views must be attached *after* the source views.  pyqtgraph
  resolves pixel sizes and mouse events through ``scene.views()[0]``, so
  the source has to stay first.
* All three panes share a single uniform scale, so text and markers keep
  their proportions; if the projector's aspect ratio differs from the
  display area's, the result is letterboxed on black.

What does not mirror: real child widgets of the source views — i.e. the
inline label ``QLineEdit`` — since they are not scene items.  Typed text
shows up once committed.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, QEvent, QTimer
from PyQt6.QtGui import QColor, QPalette, QTransform, QKeySequence, QShortcut
from PyQt6.QtWidgets import QWidget, QGraphicsView, QFrame, QLabel


class _MirrorView(QGraphicsView):
    """Passive second view of a display widget's scene."""

    def __init__(self, source: QGraphicsView, parent: QWidget):
        super().__init__(source.scene(), parent)
        self._source = source
        self.setInteractive(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setRenderHints(source.renderHints())
        self.setBackgroundBrush(source.backgroundBrush())

    def source_size(self) -> tuple[int, int]:
        vp = self._source.viewport()
        if not self._source.isVisible():
            return vp.width(), 0
        return vp.width(), vp.height()

    def sync(self, scale: float) -> None:
        self.setSceneRect(self._source.sceneRect())
        self.setTransform(QTransform.fromScale(scale, scale))


class MirrorWindow(QWidget):
    """Window mirroring the display widgets, full screen or windowed.

    Full screen it is frameless; windowed it has an ordinary frame so it
    can be moved and resized.  Double-click toggles between the two.
    """

    _BASE_FLAGS = Qt.WindowType.Window | Qt.WindowType.WindowDoesNotAcceptFocus

    def __init__(self, sources: list[QGraphicsView], parent: QWidget):
        # A top-level window owned by ``parent`` so it dies with it.
        super().__init__(parent, self._BASE_FLAGS)
        self.setWindowTitle("Ozen — Mirror")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(0, 0, 0))
        self.setPalette(pal)

        self._sources = sources
        self._views = [_MirrorView(src, self) for src in sources]
        for src in sources:
            src.installEventFilter(self)

        # Frozen snapshot, shown on top of the live views.
        self._freeze_label = QLabel(self)
        self._freeze_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._freeze_label.hide()
        self._frozen_pixmap = None

        # Resize events reach the filter before the source has updated
        # its scene rect, so coalesce and relayout on the next loop pass.
        self._relayout_timer = QTimer(self)
        self._relayout_timer.setSingleShot(True)
        self._relayout_timer.setInterval(0)
        self._relayout_timer.timeout.connect(self._relayout)

        # Escape on the mirror itself (if it ever gets focus) hides it.
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.hide)

    # ------------------------------------------------------------------
    # Showing

    def show_on(self, screen, fullscreen: bool = True) -> None:
        """Show on ``screen``, full screen or as a half-screen window."""
        self.hide()
        self.setScreen(screen)
        geom = screen.geometry()
        self._apply_frame(fullscreen)
        if fullscreen:
            # X11 needs the move; Wayland uses the screen set above.
            self.move(geom.topLeft())
            self.showFullScreen()
        else:
            self.resize(geom.width() // 2, geom.height() // 2)
            self.move(geom.center() - self.rect().center())
            self.showNormal()
        self.raise_()
        self._relayout()

    def set_fullscreen(self, fullscreen: bool) -> None:
        """Switch between full screen and windowed on the current screen."""
        if fullscreen == self.isFullScreen() or not self.isVisible():
            return
        screen = self.screen()
        self.show_on(screen, fullscreen)
        self.fullscreen_changed(fullscreen)

    def fullscreen_changed(self, fullscreen: bool) -> None:
        """Hook for the owner (set by MainWindow to keep its menu in sync)."""

    def _apply_frame(self, fullscreen: bool) -> None:
        flags = self._BASE_FLAGS
        if fullscreen:
            flags |= Qt.WindowType.FramelessWindowHint
        if self.windowFlags() != flags:
            self.setWindowFlags(flags)

    def mouseDoubleClickEvent(self, event):
        self.set_fullscreen(not self.isFullScreen())

    @property
    def is_frozen(self) -> bool:
        return self._freeze_label.isVisible()

    def set_frozen(self, frozen: bool) -> None:
        """Freeze the current picture while the main window keeps moving."""
        if frozen == self.is_frozen:
            return
        if frozen:
            self._frozen_pixmap = self.grab()
            self._fit_frozen()
            self._freeze_label.raise_()
            self._freeze_label.show()
        else:
            self._freeze_label.hide()
            self._freeze_label.clear()
            self._frozen_pixmap = None

    def _fit_frozen(self) -> None:
        """Scale the snapshot to the window (it may have changed size)."""
        self._freeze_label.setGeometry(self.rect())
        if self._frozen_pixmap is not None:
            self._freeze_label.setPixmap(self._frozen_pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def detach(self) -> None:
        """Drop scene references before the sources are destroyed."""
        for src in self._sources:
            src.removeEventFilter(self)
        for view in self._views:
            view.setScene(None)

    # ------------------------------------------------------------------
    # Layout

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show,
                            QEvent.Type.Hide):
            if self.isVisible():
                self._relayout_timer.start()
        return False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout()

    def showEvent(self, event):
        super().showEvent(event)
        self._relayout_timer.start()

    def _relayout(self) -> None:
        sizes = [v.source_size() for v in self._views]
        src_w = max((w for w, _ in sizes), default=0)
        src_h = sum(h for _, h in sizes)
        if src_w <= 0 or src_h <= 0:
            return
        scale = min(self.width() / src_w, self.height() / src_h)
        x = round((self.width() - src_w * scale) / 2)
        y = (self.height() - src_h * scale) / 2
        for view, (w, h) in zip(self._views, sizes):
            view.sync(scale)
            view.setGeometry(x, round(y), round(w * scale), round(h * scale))
            view.setVisible(h > 0)
            y += h * scale
        if self.is_frozen:
            self._fit_frozen()
