"""Main control window: status, the current subtitle + translation, and the controls.

Closing it only hides it; the app keeps running in the tray (字 icon).
Like the overlays, it is hidden from screen capture, so it can sit on top of the
video without being OCR'd.
"""
from __future__ import annotations

import html
import os
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from .. import win32
from ..hotkeys import key_name
from ..translate import BACKEND_LABELS, BACKENDS, CLAUDE_MODELS, DEEPSEEK_MODELS, find_models, model_label
from .widgets import ElidedLabel, ListCombo, breakable, color

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config


class CaptionRow(QWidget):
    """One caption: the Chinese line, and what became of it below."""

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.src, self.dst = QLabel(), QLabel()
        for lb in (self.src, self.dst):
            lb.setTextFormat(Qt.PlainText)  # text off the screen: "<b>" in it is not formatting
            lb.setWordWrap(True)
            lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(lb)
        self.src.setStyleSheet("color: #b9bbbe;")

    def set_size(self, px: int) -> None:
        f = QFont("Microsoft YaHei")
        f.setPixelSize(round(px * 0.8))
        self.src.setFont(f)
        f = QFont("Segoe UI")
        f.setPixelSize(px)
        f.setWeight(QFont.DemiBold)
        self.dst.setFont(f)

    def set_text(self, src: str, dst: str, col: str) -> None:
        self.src.setText(src)
        self.src.setVisible(bool(src))
        self.dst.setText(dst)
        self.dst.setStyleSheet(f"color: {col};")

    def height_for(self, width: int) -> int:
        return self.dst.heightForWidth(width) + (self.src.heightForWidth(width) + 2 if self.src.text() else 0)


class CaptionArea(QScrollArea):
    """The captions, one below the other. Long ones get smaller letters, then a scroll bar: the area keeps its
    height. (A label that wraps doesn't make its window grow: more than two lines were cut off.)"""

    SIZES = (19, 16, 14)
    GAP = 6

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumHeight(84)
        self.setFocusPolicy(Qt.NoFocus)
        # (the scroll bar: in the light theme it is nearly black, on a panel that is dark in both)
        self.setStyleSheet("QScrollArea, #rows { background: transparent; }"
                           "QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }"
                           "QScrollBar::handle:vertical { background: #8e9297; border-radius: 4px; min-height: 20px; }"
                           "QScrollBar::add-line, QScrollBar::sub-line { height: 0; }"
                           "QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }")
        inner = QWidget()
        inner.setObjectName("rows")
        self._lay = QVBoxLayout(inner)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(self.GAP)
        self._lay.addStretch(1)
        self.setWidget(inner)
        self.rows: list[CaptionRow] = []

    def set_rows(self, rows: list[tuple[str, str, str]]) -> None:
        """rows: (Chinese, text below it, its colour)"""
        while len(self.rows) < len(rows):
            self.rows.append(CaptionRow())
            self._lay.insertWidget(len(self.rows) - 1, self.rows[-1])
        for i, row in enumerate(self.rows):
            if i < len(rows):
                row.set_text(*rows[i])
            row.setVisible(i < len(rows))
        self._fit()
        self.verticalScrollBar().setValue(0)

    def _fit(self) -> None:
        rows = [r for r in self.rows if not r.isHidden()]
        for px in self.SIZES:
            for r in rows:
                r.set_size(px)
            if sum(r.height_for(self.width()) for r in rows) + self.GAP * (len(rows) - 1) <= self.height():
                break

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit()


class ControlWindow(QWidget):
    def __init__(self, ctl, cfg: "Config", monitors: list[tuple[int, str]]) -> None:
        super().__init__()
        self.ctl = ctl
        self.cfg = cfg
        self.monitors = monitors
        self.capture_excluded = False
        self._quitting = False
        self._reflagging = False
        self._told_about_tray = False
        self._state = "busy"
        self._state_text = "Starting..."
        self._scan = ""
        self._extra = 0  # how much taller the messages make the window
        self._lifted: tuple[int, QPoint] | None = None  # moved up by that much to keep them on the screen
        self._raised: tuple[QPoint, QPoint] | None = None  # by "More" at the lower edge: (from, to)
        self._compact = False
        self._full_height = 0  # of the full form, while the compact one is up
        self.dot = ""
        self.clipboard = QGuiApplication.clipboard
        from ..version import VERSION

        self.setWindowTitle(f"Subtitle Translator {VERSION}")
        self.setMinimumWidth(460)
        self._build()
        self._apply_on_top(cfg.window.always_on_top, show=False)
        self._msg_timer = QTimer(self, singleShot=True, timeout=lambda: self.show_message(""))
        self._apply_theme()
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._apply_theme)
        self.refresh()

    # ================================================================ layout
    def _build(self) -> None:
        hk = self.cfg.hotkeys
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # status line: what it's doing and the scan time first, then the source, shortened if need be
        top = QHBoxLayout()
        top.setSpacing(3)
        self.status = QLabel()
        self.status.setTextFormat(Qt.RichText)
        self.source = ElidedLabel()
        self.b_less = QPushButton("Less", clicked=lambda: self.set_compact(not self._compact))
        self.b_less.setFlat(True)
        top.addWidget(self.status)
        top.addWidget(self.source, 1)
        top.addWidget(self.b_less)
        root.addLayout(top)

        # current subtitle panel
        panel = QFrame()
        panel.setObjectName("panel")
        # (the border: on a dark theme the panel is about as dark as the window)
        panel.setStyleSheet("#panel { background: #1e1f22; border: 1px solid #3a3c40; border-radius: 8px; }"
                            "QLabel { color: #f2f2f2; background: transparent; }"
                            "QPushButton { color: #b9bbbe; background: transparent; border: none; font-size: 11px; }"
                            "QPushButton:hover, QPushButton:focus { color: #ffffff; text-decoration: underline; }"
                            "QPushButton:disabled { color: #5c5f66; }")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(14, 10, 14, 8)
        pl.setSpacing(4)
        self.area = CaptionArea()
        self.meta = QLabel()
        self.meta.setStyleSheet("color: #8e9297; font-size: 11px;")
        self.b_copy = QPushButton("Copy", clicked=self._copy)
        self.b_copy.setToolTip("Copy the Chinese and its translation")
        low = QHBoxLayout()
        low.addWidget(self.meta, 1)
        low.addWidget(self.b_copy)
        pl.addWidget(self.area, 1)
        pl.addLayout(low)
        root.addWidget(panel, 1)
        self._shown: list[tuple[str, str]] = []  # what Copy copies
        self.show_waiting()

        # buttons
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.b_run = QPushButton(clicked=lambda: self.ctl.toggle_run())
        self.b_debug = QPushButton("Show &all text", checkable=True, clicked=lambda: self.ctl.toggle_debug())
        self.b_lock = QPushButton("&Lock to subtitles", clicked=lambda: self.ctl.lock())
        self.b_unlock = QPushButton("&Unlock", clicked=lambda: self.ctl.unlock())
        self.b_overlay = QPushButton("O&verlay", checkable=True, clicked=lambda: self.ctl.toggle_overlay())
        self.b_move = QPushButton("Mov&e overlay", checkable=True, clicked=lambda: self.ctl.toggle_move())
        self.move_tip = f"Drag the translation to another place, then save it ({key_name(hk.move_overlay)})"
        tips = [(self.b_run, "Stop scanning, and take the translations down until you resume", hk.toggle_run),
                (self.b_debug, "Draw a box around every text it finds on the screen, with its score: shows why a line "
                               "is or isn't taken for a subtitle", hk.toggle_debug),
                (self.b_lock, "Scan only the strip where the subtitles have been: faster, and other text on the page "
                              f"is ignored. It needs to have seen {self.cfg.lock.min_samples} subtitles first",
                 hk.lock_region),
                (self.b_unlock, "Scan the whole source again", hk.unlock_region),
                (self.b_overlay, "Show or hide the translation on the screen; scanning goes on", hk.toggle_overlay)]
        for b, tip, key in tips:
            b.setToolTip(f"{tip} ({key_name(key)})")
        for i, b in enumerate((self.b_run, self.b_debug, self.b_lock, self.b_unlock, self.b_overlay, self.b_move)):
            b.setMinimumHeight(30)
            grid.addWidget(b, i // 3, i % 3)
        root.addLayout(grid)

        # everything the compact form leaves out
        self._lower = QWidget()
        lower = QVBoxLayout(self._lower)
        lower.setContentsMargins(0, 0, 0, 0)
        lower.setSpacing(10)
        root.addWidget(self._lower)

        # dropdowns
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)
        self.c_source = ListCombo()
        self.c_source.activated.connect(self._source_chosen)
        self.c_backend = ListCombo()
        for b in BACKENDS:
            self.c_backend.addItem(BACKEND_LABELS.get(b, b), b)
        self.c_backend.activated.connect(lambda i: self.ctl.set_backend(self.c_backend.itemData(i)))
        self.c_model = ListCombo()
        self.c_model.activated.connect(self._model_chosen)
        self.c_overlay = ListCombo()
        self.c_overlay.addItem("Bottom of the screen", "fixed")
        self.c_overlay.setItemData(0, "Or wherever you drag it with Move overlay", Qt.ToolTipRole)
        self.c_overlay.addItem("On the subtitle", "subtitle")
        self.c_overlay.setItemData(1, "Each translation goes over its own subtitle and covers the Chinese (next to it, with a transparent background)", Qt.ToolTipRole)
        self.c_overlay.activated.connect(lambda i: self.ctl.set_overlay_mode(self.c_overlay.itemData(i)))
        self.cb_transparent = QCheckBox("Transparent &background")
        self.cb_transparent.setToolTip("No black box behind the translation, just outlined text. On the subtitle, it "
                                       "then goes above the Chinese line instead of over it")
        self.cb_transparent.toggled.connect(lambda on: self.ctl.set_transparent(on))
        self.c_danmaku = ListCombo()
        self.c_danmaku.addItem("Auto-detect", "auto")
        self.c_danmaku.addItem("Off (faster: no waiting for a second look)", "off")
        self.c_danmaku.addItem("On (always wait for a second look)", "on")
        self.c_danmaku.setToolTip("With no danmaku on screen, captions can be shown one scan sooner")
        self.c_danmaku.activated.connect(lambda i: self.ctl.set_danmaku(self.c_danmaku.itemData(i)))

        def label(text: str, field: QWidget) -> QLabel:
            lb = QLabel(text)
            lb.setBuddy(field)  # its name for a screen reader, and Alt + the letter goes to it
            return lb

        form.addWidget(label("&Capture", self.c_source), 0, 0)
        form.addWidget(self.c_source, 0, 1, 1, 3)
        form.addWidget(label("&Translator", self.c_backend), 1, 0)
        form.addWidget(self.c_backend, 1, 1)
        form.addWidget(label("&Model", self.c_model), 1, 2)
        form.addWidget(self.c_model, 1, 3)
        form.addWidget(label("&Overlay", self.c_overlay), 2, 0)
        form.addWidget(self.c_overlay, 2, 1, 1, 2)
        form.addWidget(self.cb_transparent, 2, 3)
        form.addWidget(label("&Danmaku", self.c_danmaku), 3, 0)
        form.addWidget(self.c_danmaku, 3, 1, 1, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        lower.addLayout(form)

        # footer
        foot = QHBoxLayout()
        self.cb_top = QCheckBox("Sta&y on top")
        self.cb_top.setChecked(self.cfg.window.always_on_top)
        self.cb_top.toggled.connect(self._on_top_toggled)
        foot.addWidget(self.cb_top)
        foot.addStretch(1)
        foot.addWidget(QPushButton("&Settings...", clicked=lambda: self.ctl.open_settings()))
        foot.addWidget(QPushButton("&Hide to tray", clicked=self.hide))
        foot.addWidget(QPushButton("&Quit", clicked=lambda: self.ctl.quit()))
        lower.addLayout(foot)

        keys = ((hk.toggle_run, "pause"), (hk.toggle_debug, "show all text"), (hk.lock_region, "lock"),
                (hk.unlock_region, "unlock"), (hk.toggle_overlay, "overlay"), (hk.move_overlay, "move"), (hk.quit, "quit"))
        self.hint = QLabel("Hotkeys: " + " · ".join(f"{key_name(k)} {what}" for k, what in keys))
        self.hint.setWordWrap(True)
        lower.addWidget(self.hint)

        # Messages last: when one comes or goes, no button moves away from under the mouse.
        self._notes = QWidget()
        nl = QVBoxLayout(self._notes)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.setSpacing(4)
        self.problem = QLabel()  # something that stays wrong until it's dealt with
        self.message = QLabel()  # an answer, for some seconds
        for lb in (self.problem, self.message):
            lb.setTextFormat(Qt.PlainText)
            lb.setWordWrap(True)
            nl.addWidget(lb)
        self._problems: dict[str, str] = {}
        self._notes.hide()
        root.addWidget(self._notes)

    def _apply_theme(self) -> None:
        self.hint.setStyleSheet(f"color: {color('hint')}; font-size: 11px;")
        self.problem.setStyleSheet(f"color: {color('problem')};")
        self._render_status()

    # ============================================================ window
    def place_initially(self) -> None:
        w = self.cfg.window
        self.adjustSize()
        pos = w.position
        screen = QGuiApplication.screenAt(self._pt(pos)) if pos and len(pos) == 2 else None
        g = (screen or QGuiApplication.primaryScreen()).availableGeometry()
        if w.size and len(w.size) == 2:
            self.resize(min(int(w.size[0]), g.width()), min(int(w.size[1]), g.height() - 40) + self._extra)
        if w.compact:
            self.set_compact(True)
        if screen is not None:
            self.move(int(pos[0]), int(pos[1]))
        else:  # right-hand side of the primary screen, out of the way of a left-aligned player
            self.move(g.right() - self.width() - 40, g.top() + (g.height() - self.height()) // 3)

    @staticmethod
    def _pt(pos):
        return QPoint(int(pos[0]) + 20, int(pos[1]) + 20)

    def set_compact(self, on: bool) -> None:
        """The compact form leaves out what is below the main buttons (not the messages)."""
        if on == self._compact:
            return
        if on:
            self._full_height = self.height() - self._extra
        self._compact = on
        self._lower.setVisible(not on)
        self.b_less.setText("More" if on else "Less")
        self.b_less.setToolTip("Show all controls" if on else "Show only the captions and the main buttons")
        self.layout().activate()
        if on and self._raised and self.pos() == self._raised[1]:
            self.move(self._raised[0])  # back down to where it was
        self._raised = None
        self.resize(self.width(), 0 if on else self._full_height + self._extra)  # 0: as low as it goes
        if not on and self.isVisible() and not self.isMaximized() and self.screen() is not None:
            # from the edge of the screen, where the compact form fits, it would open downwards out of sight
            area, g, was = self.screen().availableGeometry(), self.frameGeometry(), self.pos()
            by = min(g.bottom() - area.bottom(), g.top() - area.top())
            if by > 0:
                self.move(was.x(), was.y() - by)
                self._raised = was, self.pos()
        self.cfg.set("window.compact", on)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._keep_on_screen()
        if self.cfg.overlay.hide_from_capture and not os.environ.get("SUBTRANS_SHOW_IN_CAPTURE"):
            self.capture_excluded = win32.exclude_from_capture(int(self.winId()))

    def closeEvent(self, e) -> None:  # noqa: N802
        if self._quitting:
            e.accept()
            return
        e.ignore()
        self.hide()

    def hideEvent(self, e) -> None:  # noqa: N802
        super().hideEvent(e)
        if e.spontaneous():
            return  # minimised: it is still in the taskbar
        if not self._quitting and not self._reflagging:
            self.remember_position()
            if not self._told_about_tray:
                self._told_about_tray = True
                self.ctl.notify("Still running in the tray. Click the 字 icon to reopen this window.")

    def remember_position(self) -> None:
        if self.isMinimized() or self.isMaximized():
            return  # not the place and size it goes back to
        p = self.pos()
        lifted = self._lifted[0] if self._lifted and self._lifted[1] == p else 0
        self.cfg.set("window.position", [p.x(), p.y() + lifted])
        self.cfg.set("window.size", [self.width(), self._full_height if self._compact else self.height() - self._extra])

    def prepare_quit(self) -> None:
        if self.isVisible():
            self.remember_position()
        self._quitting = True
        self.close()

    def bring_up(self) -> None:
        self.show()
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.raise_()
        self.activateWindow()

    def _apply_on_top(self, on: bool, show: bool = True) -> None:
        # changing window flags hides the window; don't treat that as the user hiding it
        was_visible = self.isVisible()
        self._reflagging = True
        self.setWindowFlag(Qt.WindowStaysOnTopHint, on)
        if show and was_visible:
            self.show()
        self._reflagging = False

    def _on_top_toggled(self, on: bool) -> None:
        self.cfg.set("window.always_on_top", on)
        self._apply_on_top(on)

    # ============================================================ state in
    def set_status(self, state: str, text: str) -> None:
        """state: ok | paused | busy | error. Only "ok" is green, and shows the scan figures."""
        self._state, self._state_text = state, text
        self._render_status()

    def set_source_desc(self, desc: str) -> None:
        self.source.setText(desc)
        self._render_status()

    def set_scan(self, ms: float | None, boxes: int | None) -> None:
        self._scan = "" if ms is None else f"{ms:.0f} ms · {boxes} texts"
        self._render_status()

    def _render_status(self) -> None:
        parts = [f"<b>{html.escape(self._state_text, quote=False)}</b>"]
        if self._scan and self._state == "ok":
            parts.append(self._scan)
        if self.source.text():
            parts.append("")
        self.dot = color(self._state)
        self.status.setText(f"<span style='color:{self.dot}; font-size:14px;'>●</span>&nbsp; " + " · ".join(parts))
        self.status.setToolTip("Time per scan, and how many texts are on the screen" if self._state == "ok" else "")

    # ------------------------------------------------------------ messages
    def show_message(self, text: str, seconds: float = 10.0) -> None:
        self.message.setText(text)
        self._fit_notes()
        if text:
            self._msg_timer.start(int(seconds * 1000))
        else:
            self._msg_timer.stop()

    def set_problem(self, about: str, text: str) -> None:
        """Something that stays wrong until it's dealt with. ``about``: what it replaces; "" ends it."""
        self._problems[about] = text
        self.problem.setText(breakable("\n".join(t for t in self._problems.values() if t)))
        self._fit_notes()

    def _fit_notes(self, resizing: bool = False) -> None:
        """Give the messages the height their text needs, and the window that much more (or less again), so
        everything else keeps its place and size. ``resizing``: the user is at it, leave the window alone."""
        root = self.layout()
        m = root.contentsMargins()
        width = self.width() - m.left() - m.right()
        heights = []
        for lb in (self.problem, self.message):
            lb.setVisible(bool(lb.text()))
            if lb.text():
                heights.append(lb.heightForWidth(width))
                lb.setFixedHeight(heights[-1])
        extra = sum(heights) + 4 * (len(heights) - 1) + root.spacing() if heights else 0
        height, self._extra = self.height() + extra - self._extra, extra
        self._notes.setVisible(bool(heights))
        if resizing:
            return
        root.activate()
        self.resize(self.width(), height)
        self._keep_on_screen()

    def _keep_on_screen(self) -> None:
        """A message below the edge of the screen can't be read: move up for it, and back down afterwards."""
        if self._lifted is not None:
            by, to = self._lifted
            if self.pos() == to:
                self.move(to.x(), to.y() + by)
            self._lifted = None
        if self._extra and self.isVisible() and not self.isMaximized() and self.screen() is not None:
            by = self.frameGeometry().bottom() - self.screen().availableGeometry().bottom()
            if 0 < by <= self._extra:  # (further down than that, it was put there)
                p = self.pos()
                self.move(p.x(), p.y() - by)
                self._lifted = by, self.pos()

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if e.size().width() != e.oldSize().width() and (self.problem.text() or self.message.text()):
            self._fit_notes(resizing=True)

    # ------------------------------------------------------------ captions
    @property
    def rows(self) -> list[CaptionRow]:
        return self.area.rows

    def show_waiting(self, long: bool = False) -> None:
        """Before the first caption. ``long``: it has been scanning for a while without finding one."""
        self.area.set_rows([("", "Nothing found yet. \"Show all text\" shows what is being read."
                             if long else "Waiting for a subtitle...", "#8e9297")])
        self.meta.setText("")
        self._shown = []
        self.b_copy.setEnabled(False)

    def show_captions(self, caps: list[tuple[str, str | None, str]], meta: str = "", ended: bool = False) -> None:
        """caps: (Chinese, English or None while it is being translated, error) of each caption on screen.
        ``ended``: they have just gone; they stay readable, but dimmed."""
        rows = []
        for src, out, err in caps:
            if err:
                rows.append((src, f"Translation failed: {err}", "#ff8a80"))
            elif out is None:
                rows.append((src, "(gone before it was translated)" if ended else "translating...", "#8e9297"))
            else:
                rows.append((src, out, "#8e9297" if ended else "#f2f2f2"))
        self.area.set_rows(rows)
        self.meta.setText(meta)
        self._shown = [(src, out or "") for src, out, _ in caps]
        self.b_copy.setEnabled(True)

    def _copy(self) -> None:
        self.clipboard().setText("\n".join(x for pair in self._shown for x in pair if x))
        self.b_copy.setText("Copied")
        QTimer.singleShot(1500, self, lambda: self.b_copy.setText("Copy"))

    # ================================================================ refresh
    def refresh(self) -> None:
        ctl, c = self.ctl, self.cfg
        pipe = ctl.pipeline
        dead = ctl.stopped
        self.b_run.setText("&Resume" if pipe.paused else "&Pause")
        self.b_run.setEnabled(not dead)
        self.b_debug.setChecked(pipe.debug)
        self.b_lock.setEnabled(not pipe.locked and not dead)
        self.b_unlock.setEnabled(pipe.locked and not dead)
        self.b_overlay.setChecked(not ctl.overlay.user_hidden)
        self.b_overlay.setText("O&verlay on" if not ctl.overlay.user_hidden else "O&verlay off")
        self.b_move.setChecked(ctl.overlay.move_mode)
        self.b_move.setText("Sav&e position" if ctl.overlay.move_mode else "Mov&e overlay")
        following = c.overlay.position_mode == "subtitle"
        self.b_move.setEnabled(not following)
        self.b_move.setToolTip("Not used while the translation goes on the subtitle" if following else self.move_tip)
        self.c_overlay.setCurrentIndex(max(0, self.c_overlay.findData(c.overlay.position_mode)))
        self.cb_transparent.blockSignals(True)
        self.cb_transparent.setChecked(bool(c.overlay.transparent_bg))
        self.cb_transparent.blockSignals(False)
        self.c_danmaku.setCurrentIndex(max(0, self.c_danmaku.findData(str(c.heuristics.danmaku).lower())))

        # capture source
        self.c_source.clear()
        sel = 0
        for idx, label in self.monitors:
            self.c_source.addItem(f"Whole screen {label}", ("screen", idx))
            if c.capture.source == "screen" and c.capture.monitor == idx:
                sel = self.c_source.count() - 1
        win_label = "Window..." + (f"  ({c.capture.window_title[:80]})" if c.capture.source == "window" else "")
        self.c_source.addItem(win_label, ("window", 0))
        self.c_source.setToolTip(c.capture.window_title if c.capture.source == "window" else "")
        if c.capture.source == "window":
            sel = self.c_source.count() - 1
        reg = c.capture.region
        reg_label = "Drag-select region..." + (f"  ({reg[2]}x{reg[3]})" if c.capture.source == "region" and reg else "")
        self.c_source.addItem(reg_label, ("region", 0))
        if c.capture.source == "region":
            sel = self.c_source.count() - 1
        self.c_source.setCurrentIndex(sel)

        # translator + model
        i = self.c_backend.findData(c.translate.backend)
        self.c_backend.setCurrentIndex(max(0, i))
        self.c_model.clear()
        if c.translate.backend == "claude":
            models, cur = CLAUDE_MODELS, c.translate.claude.model
        elif c.translate.backend == "deepseek":
            models, cur = DEEPSEEK_MODELS, c.translate.deepseek.model
        elif c.translate.backend == "local":
            models, cur = find_models(), c.translate.local.model
        else:
            models, cur = [], ""
        if cur and cur not in models:
            models = [*models, cur]
        local = c.translate.backend == "local"
        for m in models or ["-"]:
            # local models are files: show a name, keep the path as the item's data
            self.c_model.addItem(model_label(m) if local and models else m, m)
            if local and models:
                self.c_model.setItemData(self.c_model.count() - 1, model_label(m, detail=False), ListCombo.SHORT)
        self.c_model.setEnabled(bool(models))
        self.c_model.setToolTip("Per line while OCR runs: Qwen2.5 about 0.5 s, Hy-MT2 about 0.6 s (better "
                                "translations), Index-Translate about 1.3 s (best translations)" if local else "")
        if cur:
            self.c_model.setCurrentIndex(max(0, self.c_model.findData(cur)))

    def _source_chosen(self, index: int) -> None:
        kind, idx = self.c_source.itemData(index)
        if kind == "screen":
            self.ctl.set_source_screen(idx)
        elif kind == "window":
            self.ctl.pick_window()
        else:
            self.ctl.pick_region()
        self.refresh()  # until the region is drawn, and if a picker was cancelled: what is scanned now

    def _model_chosen(self, index: int) -> None:
        model = self.c_model.itemData(index) or self.c_model.itemText(index)
        if self.cfg.translate.backend == "claude":
            self.ctl.set_claude_model(model)
        elif self.cfg.translate.backend == "deepseek":
            self.ctl.set_deepseek_model(model)
        elif self.cfg.translate.backend == "local":
            self.ctl.set_local_model(model)
