"""Drag-select a capture region over the whole desktop. Emits physical pixels."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .geometry import logical_to_phys, virtual_desktop


class RegionSelector(QWidget):
    selected = Signal(int, int, int, int)  # left, top, width, height (physical px)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setCursor(Qt.CrossCursor)
        self._a: QPoint | None = None
        self._b: QPoint | None = None

    def start(self) -> None:
        self.setGeometry(virtual_desktop())
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def _sel(self) -> QRect | None:
        if self._a is None or self._b is None:
            return None
        return QRect(self._a, self._b).normalized()

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))
        r = self._sel()
        if r:
            p.setCompositionMode(QPainter.CompositionMode_Clear)
            p.fillRect(r, Qt.transparent)
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)
            p.setPen(QPen(QColor(255, 220, 60), 2))
            p.drawRect(r)
        f = QFont("Segoe UI")
        f.setPixelSize(20)
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(self.rect().adjusted(0, 40, 0, 0), Qt.AlignHCenter | Qt.AlignTop,
                   "Drag to select the area to scan for subtitles  -  Esc to cancel")

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.LeftButton:
            self._a = self._b = e.position().toPoint()
            self.update()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._a is not None:
            self._b = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        r = self._sel()
        if r is None or r.width() < 10 or r.height() < 10:
            self._a = self._b = None
            self.update()
            return
        g = self.geometry()
        x0, y0 = logical_to_phys(g.x() + r.left(), g.y() + r.top())
        x1, y1 = logical_to_phys(g.x() + r.right(), g.y() + r.bottom())
        self.selected.emit(x0, y0, x1 - x0, y1 - y0)
        self.close()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            self.close()
