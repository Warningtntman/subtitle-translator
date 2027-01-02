"""The translated-subtitle overlay: frameless, always on top, click-through,
hidden from screen capture (so we never OCR our own text)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .. import win32
from ..config import OverlayCfg
from .geometry import screen_for_monitor, virtual_desktop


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


# Scripts written without spaces: Thai, Lao, Burmese, Khmer, kana, Chinese. (Not their punctuation, which can
# stand behind an English word, and not Korean.)
_SPACELESS = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
                        "\uf900-\ufaff\U00020000-\U0003ffff]+")


def _longest_word(text: str, fm: QFontMetricsF) -> float:
    """Narrower than this, wrap_text has to break inside a word. (Scripts without spaces can be broken
    anywhere: for them, a few characters.)"""
    parts = [x for w in text.split() for x in (*_SPACELESS.split(w), *(run[:4] for run in _SPACELESS.findall(w)))]
    return max(map(fm.horizontalAdvance, parts), default=0.0)


def _narrowest(text: str, fm: QFontMetricsF, max_w: float, rows: int) -> list[str]:
    """Wrapped to the smallest width that gives at most ``rows`` lines (max_w at most)."""
    flat = " ".join(text.split())
    even = fm.horizontalAdvance(flat) / rows - fm.horizontalAdvance(" ")  # it can't be less than that
    lo, hi = min(max(_longest_word(text, fm), even), max_w), max_w
    if len(wrap_text(text, fm, lo)) <= rows:
        return wrap_text(text, fm, lo)
    while hi - lo > 2:
        mid = (lo + hi) / 2
        if len(wrap_text(text, fm, mid)) <= rows:
            hi = mid
        else:
            lo = mid
    return wrap_text(text, fm, hi)


def balanced(text: str, fm: QFontMetricsF, max_w: float) -> list[str]:
    """wrap_text, with no more lines but each about equally long, instead of a last one of a word or two."""
    lines: list[str] = []
    for para in text.split("\n"):
        if para.strip():
            rows = len(wrap_text(para, fm, max_w))
            lines += [" ".join(para.split())] if rows == 1 else _narrowest(para, fm, max_w, rows)
    return lines or [""]


class _Widths:
    """QFontMetricsF.horizontalAdvance that measures each text once: trying out widths asks for the same again
    and again."""

    def __init__(self, font: QFont) -> None:
        self._fm = QFontMetricsF(font)
        self._known: dict[str, float] = {}

    def horizontalAdvance(self, text: str) -> float:  # noqa: N802
        w = self._known.get(text)
        if w is None:
            w = self._known[text] = self._fm.horizontalAdvance(text)
        return w


@lru_cache(maxsize=256)
def _lines(text: str, font: str, max_w: float, rows: int = 0) -> tuple[str, ...]:
    """``text`` in lines of at most ``max_w``, each about equally long. ``rows``: as narrow as that many lines
    allow, if it fits in them. Remembered: a caption is laid out again whenever it moves, or another one
    changes. (font: QFont.toString())"""
    f = QFont()
    f.fromString(font)
    fm = _Widths(f)
    if rows and len(wrap_text(text, fm, max_w)) <= rows:
        return tuple(_narrowest(text, fm, max_w, rows))
    return tuple(balanced(text, fm, max_w))


def is_column(w: float, h: float) -> bool:
    return h >= 1.5 * max(w, 1)


def spread(rects: list[QRect], screen: QRect, gap: int = 2) -> list[int]:
    """How far to move each box up (-) or down (+) so that none covers another. The lower one of two moves
    down; if that's too low for the screen, the ones above it move up."""
    order = sorted(range(len(rects)), key=lambda i: rects[i].center().y())
    top = [r.top() for r in rects]

    def beside(i: int, j: int) -> bool:
        return rects[i].right() < rects[j].left() or rects[j].right() < rects[i].left()

    for n, i in enumerate(order):
        for j in order[:n]:
            if not beside(i, j) and top[i] < top[j] + rects[j].height():
                top[i] = top[j] + rects[j].height() + gap
    for n in range(len(order) - 1, -1, -1):
        i = order[n]
        low = max(screen.top() + screen.height(), rects[i].top() + rects[i].height())
        for j in order[n + 1:]:
            if not beside(i, j):
                low = min(low, top[j] - gap)
        top[i] = max(min(top[i], low - rects[i].height()), min(screen.top(), rects[i].top()))
    return [t - r.top() for t, r in zip(top, rects)]


def sideways(rects: list[QRect], rows: list[tuple[int, int]], screen: QRect, gap: int = 2) -> list[QRect]:
    """Move boxes whose subtitles are side by side (``rows``: pairs of them) left and right until none covers
    another: each by half, or one of them by more at the edge of the screen."""
    rects = [QRect(r) for r in rects]
    right_edge = screen.x() + screen.width()
    for _ in rects:  # moving one can push it onto the next
        for a, b in rows:
            if rects[a].intersects(rects[b]):
                left, right = (rects[a], rects[b]) if rects[a].center().x() <= rects[b].center().x() else (rects[b], rects[a])
                by = left.x() + left.width() + gap - right.x()
                back = min(by // 2, max(0, left.x() - screen.x()))
                on = min(by - back, max(0, right_edge - right.x() - right.width()))
                back = min(by - on, max(0, left.x() - screen.x()))
                left.translate(-back, 0)
                right.translate(on, 0)
    return rects


def off_the_chinese(places: list[list[tuple[QRect, int, int]]], chinese: list[QRect], screen: QRect) -> list[QRect]:
    """Where each translation goes when there is no box to hide the Chinese: on none of the subtitles, and on
    no other translation. ``places``: for each, where it could go, best first, each with the direction (x, y)
    that leads further away from its own subtitle."""
    out: list[QRect] = []
    for options in places:
        blocks = [*chinese, *out]

        def free(r: QRect) -> bool:
            return screen.contains(r) and not any(r.intersects(b) for b in blocks)

        found = next((r for r, _, _ in options if free(r)), None)
        for r, dx, dy in options if found is None and options[0][1:] != (0, 0) else ():
            r = QRect(r)
            while screen.contains(r) and not free(r):  # on past what is in the way
                b = next(b for b in blocks if r.intersects(b))
                if dy:
                    r.moveTop(b.y() + b.height() if dy > 0 else b.y() - r.height())
                else:
                    r.moveLeft(b.x() + b.width() if dx > 0 else b.x() - r.width())
            if free(r):
                found = r
                break
        out.append(found if found is not None else QRect(options[0][0]))
    return out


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


@dataclass
class _Layout:
    font: QFont
    lines: list[str]
    orig_lines: list[str]
    width: int  # of the box
    height: int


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
        self._note = ""  # a small line below the text: the translation failed
        self._room = 0.0  # if not 0: how wide the box may be, for another caption beside it
        self._shift = QPoint()  # moved by this much, off another caption's box
        self.move_key = ""  # the hotkey that saves the position, for the text in the box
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
                     line_height: float = 0.0, failed: bool = False, room: float = 0.0,
                     shift: QPoint = QPoint()) -> None:
        """target / line_height: where the original subtitle is (logical px); used when
        position_mode is 'subtitle'. failed: ``text`` is the Chinese, for want of a translation; it says so.
        room / shift: see show_captions."""
        self._text = text
        self._orig = original if self.cfg.show_original else ""
        self._note = "translation failed" if failed else ""
        self._room, self._shift = room, shift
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
        self._drag = None  # (saved with the hotkey while the mouse button was still down)
        self._apply_flags(click_through=not on)
        if not on:
            self.setGeometry(self._on_screen(self.geometry()))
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

    def _on_screen(self, g: QRect) -> QRect:
        """``g`` moved onto the screen that most of it is on. (Dropped a little over the edge, the box was
        saved there, and at the next start or line it was taken for lost: back to the default place.)"""
        def share(s) -> int:
            r = s.geometry().intersected(g)
            return max(r.width(), 0) * max(r.height(), 0)

        best = max(QGuiApplication.screens(), key=share)
        s = (best if share(best) else screen_for_monitor(self.monitor)).geometry()
        return QRect(max(s.left(), min(g.x(), s.left() + s.width() - g.width())),
                     max(s.top(), min(g.y(), s.top() + s.height() - g.height())), g.width(), g.height())

    def _anchor(self) -> tuple[int, int]:
        if self.cfg.position and len(self.cfg.position) == 2:
            x, y = int(self.cfg.position[0]), int(self.cfg.position[1])
            # Saved on a display that's gone, or before the scaling changed (logical pixels): it can
            # be off every screen now, and the overlay would be drawn where nobody sees it.
            if QGuiApplication.screenAt(QPoint(x, y - 1)) is not None:
                return x, y
        g = screen_for_monitor(self.monitor).availableGeometry()
        return g.center().x(), g.bottom() - int(self.cfg.bottom_margin)

    def _box(self, font: QFont, lines: list[str], orig_lines: list[str], note: str) -> _Layout:
        fm, fo = QFontMetricsF(font), QFontMetricsF(self.font_orig)
        small = orig_lines + ([note] if note else [])
        w = max([fm.horizontalAdvance(ln) for ln in lines] + [fo.horizontalAdvance(ln) for ln in small])
        h = len(lines) * fm.lineSpacing() + len(small) * fo.lineSpacing()
        return _Layout(font, lines, orig_lines, int(w + 2 * self.PAD_X + 4), int(h + 2 * self.PAD_Y + 4))

    def _over_subtitle(self, text: str, orig: str, note: str, t: QRectF, line_height: float,
                       room: float) -> tuple[_Layout, list[tuple[QRect, int, int]]]:
        """The box for a caption whose Chinese is at ``t``: what is in it, and where it can go (best first; see
        off_the_chinese)."""
        c = self.cfg
        font = QFont(self.font_main)
        font.setPixelSize(int(max(c.follow_min_font, min(c.follow_max_font, line_height * float(c.follow_font_scale)))))
        fm, fo = QFontMetricsF(font), QFontMetricsF(self.font_orig)
        key, key_orig = font.toString(), self.font_orig.toString()
        screen = QGuiApplication.screenAt(t.center().toPoint())
        area = screen.geometry() if screen is not None else virtual_desktop()
        if not QRectF(area).contains(t):  # it reaches onto another screen
            area = virtual_desktop()
        max_w = (screen or self.screen()).geometry().width() * float(c.max_width_frac) - 2 * self.PAD_X
        max_w = max(max_w, t.width())
        margin = float(c.cover_margin)
        column = is_column(t.width(), t.height())
        rows = 0
        if column:
            # Beside or over a column there's its whole height to use: a wide box for one line of English
            # would be mostly empty.
            small = (len(_lines(orig, key_orig, max_w)) if orig else 0) + bool(note)
            high = t.height() + 2 * margin - 2 * self.PAD_Y - 4 - small * fo.lineSpacing()
            rows = max(1, int(high / fm.lineSpacing()))
        elif room:
            max_w = min(max_w, max(room - 2 * self.PAD_X - 4, t.width(), _longest_word(text, fm)))
        box = self._box(font, list(_lines(text, key, max_w, rows)),
                        list(_lines(orig, key_orig, max_w)) if orig else [], note)
        size = box.width, box.height
        rect = QRect(*follow_geometry((t.x(), t.y(), t.width(), t.height()), size,
                                      (area.x(), area.y(), area.width(), area.height()), margin=margin))
        if not c.transparent_bg:
            return box, [(rect, 0, 0)]
        # Nothing hides the Chinese: over it, neither could be read. Above it, or below at the top of the
        # screen; beside a column. A very long text may fit on the other sides only, or on none.
        cn = t.toAlignedRect()
        rect = QRect(rect.center().x() - size[0] // 2, rect.center().y() - size[1] // 2, *size)
        rect.moveLeft(max(area.x(), min(rect.x(), area.x() + area.width() - size[0])))
        rect.moveTop(max(area.y(), min(rect.y(), area.y() + area.height() - size[1])))
        places = []
        beside, above = ((1, 0), (-1, 0)), ((0, -1), (0, 1))
        for dx, dy in beside + above if column else above + beside:
            r = QRect(rect)
            if dx:
                r.moveLeft(cn.x() + cn.width() if dx > 0 else cn.x() - size[0])
            else:
                r.moveTop(cn.y() - size[1] if dy < 0 else cn.y() + cn.height())
            if area.contains(r):
                places.append((r, dx, dy))
        return box, places or [(rect, 0, 0)]

    def places_for(self, text: str, original: str = "", target: QRectF | None = None, line_height: float = 0.0,
                   failed: bool = False, room: float = 0.0) -> list[tuple[QRect, int, int]]:
        """Where set_subtitle with these could put the box, in 'subtitle' mode (it takes the first)."""
        return self._over_subtitle(text, original if self.cfg.show_original else "",
                                   "translation failed" if failed else "", target, line_height, room)[1]

    def _spot(self, w: int, h: int) -> tuple[int, int]:
        """Where a box of this size goes when it doesn't follow a subtitle."""
        cx, bottom = self._anchor()
        x, y = cx - w // 2, bottom - h
        on = QGuiApplication.screenAt(QPoint(cx, bottom - 1))
        if on is not None:  # a long line near a screen edge: keep the whole box on that screen
            g = on.geometry()
            x = max(g.left(), min(x, g.left() + g.width() - w))
            y = max(g.top(), min(y, g.top() + g.height() - h))
        return x, y

    def _relayout(self) -> None:
        text = self._text or (f"Subtitle overlay - drag to move, press {self.move_key or 'the move hotkey'} "
                              "again to save" if self._move_mode else "")
        if not self._move_mode and (not text or self.user_hidden):  # to be moved it has to be seen
            self.hide()
            return
        self._following = self.follow_mode_active() and self._target is not None and not self._move_mode
        if self._following:
            box, places = self._over_subtitle(text, self._orig, self._note, self._target, self._target_lh, self._room)
            self.setGeometry(places[0][0].translated(self._shift))
        else:
            scr = screen_for_monitor(self.monitor).availableGeometry()
            max_w = scr.width() * float(self.cfg.max_width_frac) - 2 * self.PAD_X
            orig = list(_lines(self._orig, self.font_orig.toString(), max_w)) if self._orig else []
            box = self._box(QFont(self.font_main), list(_lines(text, self.font_main.toString(), max_w)), orig, self._note)
            if self._drag is None:
                self.setGeometry(*self._spot(box.width, box.height), box.width, box.height)
            else:  # it's being dragged
                self.resize(box.width, box.height)
        self.font_used, self._lines, self._orig_lines = box.font, box.lines, box.orig_lines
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
        small = len(self._orig_lines) + bool(self._note)
        content_h = small * fo.lineSpacing() + len(self._lines) * fm.lineSpacing()
        y = max(self.PAD_Y, (self.height() - content_h) / 2)  # centred vertically (panel may be taller)
        for ln in self._orig_lines:
            self._draw_line(p, ln, self.font_orig, fo, y, QColor("#DDDDDD"))
            y += fo.lineSpacing()
        for ln in self._lines:
            self._draw_line(p, ln, self.font_used, fm, y, QColor(self.cfg.text_color))
            y += fm.lineSpacing()
        if self._note:
            self._draw_line(p, self._note, self.font_orig, fo, y, QColor("#FFB4AB"))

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
            self.setGeometry(self._on_screen(self.geometry()))
            self.cfg.position = list(self._place())


class NoteOverlay(SubtitleOverlay):
    """Answers to the hotkeys ("Paused"), near the top of the screen for a few seconds. Over a fullscreen video
    the control window can't be seen, and Windows may hold tray notes back. Not in the subtitles' place, and
    not switched off with the overlay: it says that it has been."""

    def __init__(self, cfg: OverlayCfg, monitor: int = 1) -> None:
        super().__init__(replace(cfg, font_size=18, position_mode="fixed", position=None, opacity=0.8,
                                 transparent_bg=False, show_original=False, max_width_frac=0.5), monitor)
        self._timer = QTimer(self, singleShot=True, timeout=lambda: self.set_subtitle(""))

    def say(self, text: str) -> None:
        self.set_subtitle(text)
        self._timer.start(2500 + 25 * len(text))

    def _spot(self, w: int, h: int) -> tuple[int, int]:
        g = screen_for_monitor(self.monitor).geometry()
        return g.center().x() - w // 2, g.top() + 48


def show_captions(boxes: list[tuple[SubtitleOverlay, dict]]) -> None:
    """Several captions, each over its own subtitle: (overlay, arguments for its set_subtitle). Where the
    English of one would cover another's: subtitles side by side share the room between them, and if that isn't
    enough, their boxes move apart sideways; others move up and down. (All of it only as far as needed: a box
    away from its subtitle leaves the Chinese uncovered.)"""
    boxes = [(ov, dict(kw)) for ov, kw in boxes]
    chinese = [kw["target"].toAlignedRect() for _, kw in boxes]
    places = [ov.places_for(**kw) for ov, kw in boxes]
    first = [p[0][0] for p in places]
    if len(boxes) < 2:
        rects = first
    else:
        on = QGuiApplication.screenAt(chinese[0].center())
        screen = on.geometry() if on is not None else virtual_desktop()
        pairs = list(combinations(range(len(boxes)), 2))
        if boxes[0][0].cfg.transparent_bg:
            rects = off_the_chinese(places, chinese, screen)
        else:
            rows = [(a, b) for a, b in pairs if _same_row(chinese[a], chinese[b])]
            for a, b in rows:
                if first[a].intersects(first[b]):
                    # (not less than a fifth of the screen: a long line would become a tower)
                    between = max(abs(chinese[a].center().x() - chinese[b].center().x()) - 2, 0.2 * screen.width())
                    for i in (a, b):
                        boxes[i][1]["room"] = min(between, boxes[i][1].get("room", between))
            first = [ov.places_for(**kw)[0][0] if "room" in kw else r for (ov, kw), r in zip(boxes, first)]
            rects = sideways(first, rows, screen)
        if any(rects[a].intersects(rects[b]) for a, b in pairs):
            rects = [r.translated(0, by) for r, by in zip(rects, spread(rects, screen))]
    for (ov, kw), r, was in zip(boxes, rects, first):
        ov.set_subtitle(**kw, shift=r.topLeft() - was.topLeft())


def _same_row(a: QRect, b: QRect) -> bool:
    """Two subtitles side by side, lines or columns."""
    high = min(a.y() + a.height(), b.y() + b.height()) - max(a.y(), b.y())
    wide = min(a.x() + a.width(), b.x() + b.width()) - max(a.x(), b.x())
    return high > 0.5 * min(a.height(), b.height()) and wide <= 0
