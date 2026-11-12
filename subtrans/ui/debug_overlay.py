"""'Show all text' mode: draws every detected text box on screen with its OCR text
and subtitle score. Click-through and excluded from capture."""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .. import win32
from ..pipeline import DebugSnapshot
from .geometry import phys_rect_to_logical, virtual_desktop

COLORS = {
    "subtitle": QColor(40, 230, 90),
    "moving": QColor(255, 70, 70),
    "static": QColor(160, 160, 160),
    "pattern": QColor(255, 160, 40),
    "unread": QColor(110, 110, 200),
    "other": QColor(70, 170, 255),
}
LEGEND = [("subtitle", "chosen subtitle"), ("moving", "danmaku (moving)"), ("static", "static text"),
          ("pattern", "ignored pattern"), ("other", "other text"), ("unread", "not read this tick")]


class DebugOverlay(QWidget):
    def __init__(self, font_size: int = 11, lock_hotkey: str = "", unlock_hotkey: str = "") -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                            | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.snap: DebugSnapshot | None = None
        self.font = QFont("Microsoft YaHei")
        self.font.setPixelSize(font_size)
        self.lock_hotkey, self.unlock_hotkey = lock_hotkey, unlock_hotkey
        self.capture_excluded = False

    def showEvent(self, e) -> None:  # noqa: N802
        self.setGeometry(virtual_desktop())
        super().showEvent(e)
        hwnd = int(self.winId())
        win32.set_click_through(hwnd, True)
        if not os.environ.get("SUBTRANS_SHOW_IN_CAPTURE"):  # dev only: lets screenshots include the debug view
            self.capture_excluded = win32.exclude_from_capture(hwnd)

    def set_snapshot(self, snap: DebugSnapshot) -> None:
        self.snap = snap
        self.update()

    def _local(self, x0, y0, x1, y1) -> QRectF:
        r = phys_rect_to_logical(x0, y0, x1, y1)
        return r.translated(-self.geometry().x(), -self.geometry().y())

    def paintEvent(self, e) -> None:  # noqa: N802
        if self.snap is None:
            return
        s = self.snap
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(self.font)
        fm = QFontMetricsF(self.font)

        l, t, w, h = s.capture_rect
        cap = self._local(l, t, l + w, t + h)
        p.setPen(QPen(QColor(255, 220, 60), 2, Qt.DashLine))
        p.drawRect(cap.adjusted(1, 1, -1, -1))
        if s.video_rect:
            p.setPen(QPen(QColor(0, 230, 230), 2, Qt.DotLine))
            p.drawRect(self._local(*s.video_rect))
        if s.lock_preview:
            ll, lt, lw, lh = s.lock_preview
            r = self._local(ll, lt, ll + lw, lt + lh)
            p.setPen(QPen(QColor(230, 80, 230), 2, Qt.DashLine))
            p.drawRect(r)
            self._label(p, fm, r.left(), r.top() - fm.height() - 4, f"lock region ({self.lock_hotkey})", QColor(230, 80, 230))

        for b in sorted(s.boxes, key=lambda b: b.kind == "subtitle"):
            col = COLORS.get(b.kind, COLORS["other"])
            r = self._local(*b.rect)
            p.setPen(QPen(col, 3 if b.kind == "subtitle" else 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            score = "excl" if b.score <= -99 else f"{b.score:.1f}"
            text = (b.text[:40] + "...") if len(b.text) > 40 else b.text
            self._label(p, fm, r.left(), r.bottom() + 1, f"{text or '?'} | {score}", col)

        # legend + timings, inside the capture rect's top-left
        tm = s.timings
        info = (f"DEBUG  det {tm.get('det', tm.get('full', 0)) * 1000:.0f} ms  rec {tm.get('rec', 0) * 1000:.0f} ms "
                f"({int(tm.get('rec_n', 0))} read, {int(tm.get('reused', 0))} reused)  "
                + ("LOCKED " + f"({self.unlock_hotkey} to unlock)" if s.locked else f"{self.lock_hotkey} = lock to subtitles"))
        x, y = cap.left() + 8, cap.top() + 8
        self._label(p, fm, x, y, info, QColor(255, 220, 60))
        y += fm.height() + 6
        for kind, name in LEGEND:
            self._label(p, fm, x, y, f"■ {name}", COLORS[kind])
            y += fm.height() + 2

    @staticmethod
    def _label(p: QPainter, fm: QFontMetricsF, x: float, y: float, text: str, col: QColor) -> None:
        w = fm.horizontalAdvance(text) + 8
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 175))
        p.drawRect(QRectF(x, y, w, fm.height() + 2))
        p.setPen(col)
        p.drawText(QRectF(x + 4, y + 1, w, fm.height()), Qt.AlignLeft | Qt.AlignVCenter, text)
