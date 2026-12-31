"""Physical (screen-capture) pixels <-> Qt logical coordinates.

mss and Win32 work in physical pixels; Qt widgets use device-independent pixels.
On Windows, Qt 6 keeps each screen's top-left at its native position and scales
its size by the screen's devicePixelRatio, so the mapping is per screen.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF
from PySide6.QtGui import QGuiApplication, QScreen

from .. import win32


def _native_rect(s: QScreen) -> QRect:
    g = s.geometry()
    d = s.devicePixelRatio()
    return QRect(g.x(), g.y(), round(g.width() * d), round(g.height() * d))


def screen_for_phys(x: float, y: float) -> QScreen:
    screens = QGuiApplication.screens()
    for s in screens:
        if _native_rect(s).contains(int(x), int(y)):
            return s
    return QGuiApplication.primaryScreen()


def phys_to_logical(x: float, y: float, screen: QScreen | None = None) -> QPointF:
    s = screen or screen_for_phys(x, y)
    g, d = s.geometry(), s.devicePixelRatio()
    return QPointF(g.x() + (x - g.x()) / d, g.y() + (y - g.y()) / d)


def logical_to_phys(x: float, y: float) -> tuple[int, int]:
    s = QGuiApplication.screenAt(QPointF(x, y).toPoint()) or QGuiApplication.primaryScreen()
    g, d = s.geometry(), s.devicePixelRatio()
    return round(g.x() + (x - g.x()) * d), round(g.y() + (y - g.y()) * d)


def phys_rect_to_logical(x0: float, y0: float, x1: float, y1: float) -> QRectF:
    a = phys_to_logical(x0, y0)
    # x1 / y1 are the first pixels outside: at a monitor's edge, those belong to the next monitor (or to
    # none), which can have another scale
    b = phys_to_logical(x1, y1, screen_for_phys(x1 - 1, y1 - 1))
    return QRectF(a, b)


def virtual_desktop() -> QRect:
    r = QRect()
    for s in QGuiApplication.screens():
        r = r.united(s.geometry())
    return r


def screen_for_monitor(index: int) -> QScreen:
    """The QScreen of an mss monitor index (from 1). Matched by position: Qt lists the main monitor
    first, Windows (and so mss) not always."""
    screens = QGuiApplication.screens()
    primary = QGuiApplication.primaryScreen()
    corners = win32.monitor_corners()
    if corners and index >= 1:
        # one that is unplugged: the first, which is what is captured then (Capturer.monitor_rect)
        corner = corners[index - 1] if index <= len(corners) else corners[0]
        for s in screens:
            if (s.geometry().x(), s.geometry().y()) == corner:
                return s
    if index <= 1 or index - 1 >= len(screens):
        return primary
    others = [s for s in screens if s is not primary]
    return others[index - 2] if index - 2 < len(others) else primary
