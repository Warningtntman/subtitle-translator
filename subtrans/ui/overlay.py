"""The translated-subtitle overlay: frameless, always on top, click-through,
hidden from screen capture (so we never OCR our own text)."""
from __future__ import annotations

import os

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .. import win32
from ..config import OverlayCfg
from .geometry import screen_for_monitor


def wrap_text(text: str, fm: QFontMetricsF, max_w: float) -> list[str]:
    """Break at spaces, and inside a run without any that is too long for a line (Chinese, a link)."""
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if fm.horizontalAdvance(trial) <= max_w:
                cur = trial
                continue
            if cur:
                lines.append(cur)
            cur = ""
            for ch in word:
                if cur and fm.horizontalAdvance(cur + ch) > max_w:
                    lines.append(cur)
                    cur = ch
                else:
                    cur += ch
        if cur:
            lines.append(cur)
    return lines or [""]


def follow_geometry(target: tuple[float, float, float, float], content: tuple[float, float],
                    screen: tuple[float, float, float, float], margin: float = 8.0) -> tuple[int, int, int, int]:
    """Where to put the panel in 'on the subtitle' mode (all logical px, (x, y, w, h)).

    The panel is centred on the original subtitle and is at least as big as it plus a margin,
    so the Chinese underneath is covered even when the English is shorter. It is kept on screen.
    """
    tx, ty, tw, th = target
    cw, ch = content
    sx, sy, sw, sh = screen
    w = min(max(cw, tw + 2 * margin), sw)
    h = min(max(ch, th + 2 * margin), sh)
    x = tx + tw / 2 - w / 2
    y = ty + th / 2 - h / 2
    x = min(max(x, sx), sx + sw - w)
    y = min(max(y, sy), sy + sh - h)
    return int(round(x)), int(round(y)), int(round(w)), int(round(h))


class SubtitleOverlay(QWidget):
    position_changed = Signal(int, int)  # logical centre-x, bottom-y

    @property
    def PAD_X(self) -> int:  # noqa: N802
        return int(self.cfg.padding_x)

    @property
    def PAD_Y(self) -> int:  # noqa: N802
        return int(self.cfg.padding_y)

    def __init__(self, cfg: OverlayCfg, monitor: int = 1) -> None:
        super().__init__()
        self.cfg = cfg
        self.monitor = monitor
        self._text = ""
        self._orig = ""
        self._move_mode = False
        self._drag: QPoint | None = None
        self._lines: list[str] = []
        self._orig_lines: list[str] = []
        self._target: QRectF | None = None  # the original subtitle on screen (logical px)
        self._target_lh = 0.0
        self._following = False
        self.capture_excluded = False
        self.user_hidden = False
        self._apply_flags(click_through=True)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.apply_style()

    # ------------------------------------------------------------ window
    def _apply_flags(self, click_through: bool) -> None:
        flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowDoesNotAcceptFocus
        if click_through:
            flags |= Qt.WindowTransparentForInput
        self.setWindowFlags(flags)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        hwnd = int(self.winId())
        win32.set_click_through(hwnd, not self._move_mode)
        if self.cfg.hide_from_capture and not os.environ.get("SUBTRANS_SHOW_IN_CAPTURE"):
            self.capture_excluded = win32.exclude_from_capture(hwnd)

    # ------------------------------------------------------------- public
    def apply_style(self) -> None:
        self.font_main = QFont(self.cfg.font_family)
        self.font_main.setPixelSize(int(self.cfg.font_size))
        self.font_main.setWeight(QFont.DemiBold)
        self.font_orig = QFont("Microsoft YaHei")
        self.font_orig.setPixelSize(max(10, int(self.cfg.font_size * 0.6)))
        self.font_used = QFont(self.font_main)
        self._relayout()

    def set_subtitle(self, text: str, original: str = "", target: QRectF | None = None,
                     line_height: float = 0.0) -> None:
        """target / line_height: where the original subtitle is (logical px); used when
        position_mode is 'subtitle'."""
        self._text = text
        self._orig = original if self.cfg.show_original else ""
        if target is not None:
            self._target, self._target_lh = target, line_height
        self._relayout()

    def follow_mode_active(self) -> bool:
        # Covering the subtitle only works if our own window is invisible to the capture;
        # otherwise the OCR would read our English instead of the Chinese underneath.
        return (self.cfg.position_mode == "subtitle" and self.cfg.hide_from_capture
                and not os.environ.get("SUBTRANS_SHOW_IN_CAPTURE"))

    def refresh(self) -> None:
        self._relayout()

    def set_monitor(self, monitor: int) -> None:
        self.monitor = monitor
        self._relayout()

    def set_user_hidden(self, hidden: bool) -> None:
        self.user_hidden = hidden
        self._relayout()

    def set_move_mode(self, on: bool) -> None:
        if on == self._move_mode:
            return
        self._move_mode = on
        self._apply_flags(click_through=not on)
        if not on:
            self.position_changed.emit(*self._place())
        self._relayout()
        if on:
            self.show()
            self.raise_()

    @property
    def move_mode(self) -> bool:
        return self._move_mode

    # ------------------------------------------------------------- layout
    def _place(self) -> tuple[int, int]:
        """Where the box is, as (centre x, bottom y): what _relayout turns back into the same place.
        (QRect's own center() and bottom() are a pixel less, so each save moved the box a pixel.)"""
        g = self.geometry()
        return g.x() + g.width() // 2, g.y() + g.height()

    def _anchor(self) -> tuple[int, int]:
        if self.cfg.position and len(self.cfg.position) == 2:
            x, y = int(self.cfg.position[0]), int(self.cfg.position[1])
            # Saved on a display that's gone, or before the scaling changed (logical pixels): it can
            # be off every screen now, and the overlay would be drawn where nobody sees it.
            if QGuiApplication.screenAt(QPoint(x, y - 1)) is not None:
                return x, y
        g = screen_for_monitor(self.monitor).availableGeometry()
        return g.center().x(), g.bottom() - int(self.cfg.bottom_margin)

    def _relayout(self) -> None:
        text = self._text or ("Subtitle overlay - drag to move, press the move hotkey again to save"
                              if self._move_mode else "")
        if not self._move_mode and (not text or self.user_hidden):  # to be moved it has to be seen
            self.hide()
            return
        scr = screen_for_monitor(self.monitor).availableGeometry()
        self._following = self.follow_mode_active() and self._target is not None and not self._move_mode
        self.font_used = QFont(self.font_main)
        if self._following:
            c = self.cfg
            px = self._target_lh * float(c.follow_font_scale)
            self.font_used.setPixelSize(int(max(c.follow_min_font, min(c.follow_max_font, px))))
            scr = self.screen().geometry() if self.screen() else scr
        max_w = scr.width() * float(self.cfg.max_width_frac) - 2 * self.PAD_X
        if self._following:
            max_w = max(max_w, self._target.width())
        fm = QFontMetricsF(self.font_used)
        fo = QFontMetricsF(self.font_orig)
        self._lines = wrap_text(text, fm, max_w)
        self._orig_lines = wrap_text(self._orig, fo, max_w) if self._orig else []
        w = max([fm.horizontalAdvance(ln) for ln in self._lines] + [fo.horizontalAdvance(ln) for ln in self._orig_lines])
        h = len(self._lines) * fm.lineSpacing() + len(self._orig_lines) * fo.lineSpacing()
        W, H = int(w + 2 * self.PAD_X + 4), int(h + 2 * self.PAD_Y + 4)
        if self._following:
            t = self._target
            from .geometry import virtual_desktop
            vd = virtual_desktop()
            self.setGeometry(*follow_geometry((t.x(), t.y(), t.width(), t.height()), (W, H),
                                              (vd.x(), vd.y(), vd.width(), vd.height()),
                                              margin=float(self.cfg.cover_margin)))
        else:
            cx, bottom = self._anchor()
            if not self._move_mode or self._drag is None:
                x, y = cx - W // 2, bottom - H
                on = QGuiApplication.screenAt(QPoint(cx, bottom - 1))
                if on is not None:  # a long line near a screen edge: keep the whole box on that screen
                    g = on.geometry()
                    x = max(g.left(), min(x, g.left() + g.width() - W))
                    y = max(g.top(), min(y, g.top() + g.height() - H))
                self.setGeometry(x, y, W, H)
            else:
                self.resize(W, H)
        if not self.isVisible():
            self.show()
        self.update()

    # -------------------------------------------------------------- paint
    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        bg = QColor(self.cfg.bg_color)
        alpha = self.cfg.cover_opacity if self._following else self.cfg.opacity
        if self.cfg.transparent_bg and not self._move_mode:  # move mode keeps the box so it can be grabbed
            alpha = 0.0
        bg.setAlphaF(max(0.0, min(1.0, float(alpha))))
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 10, 10)
        if self._move_mode:
            pen = QPen(QColor("#FFD54A"), 2, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, 10, 10)
        fo = QFontMetricsF(self.font_orig)
        fm = QFontMetricsF(self.font_used)
        content_h = len(self._orig_lines) * fo.lineSpacing() + len(self._lines) * fm.lineSpacing()
        y = max(self.PAD_Y, (self.height() - content_h) / 2)  # centred vertically (panel may be taller)
        for ln in self._orig_lines:
            self._draw_line(p, ln, self.font_orig, fo, y, QColor("#DDDDDD"))
            y += fo.lineSpacing()
        for ln in self._lines:
            self._draw_line(p, ln, self.font_used, fm, y, QColor(self.cfg.text_color))
            y += fm.lineSpacing()

    def _draw_line(self, p: QPainter, text: str, font: QFont, fm: QFontMetricsF, y: float, color: QColor) -> None:
        x = (self.width() - fm.horizontalAdvance(text)) / 2
        path = QPainterPath()
        path.addText(x, y + fm.ascent(), font, text)
        # without a box behind it, a thicker outline keeps the text readable over the video
        width = max(3.0, font.pixelSize() / 6) if self.cfg.transparent_bg else max(2.0, font.pixelSize() / 9)
        outline = QPen(QColor(self.cfg.outline_color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.strokePath(path, outline)
        p.fillPath(path, color)

    # -------------------------------------------------------- move mode
    def mousePressEvent(self, e) -> None:  # noqa: N802
        if self._move_mode and e.button() == Qt.LeftButton:
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._move_mode and self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._move_mode and self._drag is not None:
            self._drag = None
            self.cfg.position = list(self._place())
