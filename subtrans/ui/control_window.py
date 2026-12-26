"""Main control window: status, the current subtitle + translation, and the controls.

Closing it only hides it; the app keeps running in the tray (字 icon).
Like the overlays, it is hidden from screen capture, so it can sit on top of the
video without being OCR'd.
"""
from __future__ import annotations

import html
import os
import time
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from .. import win32
from ..translate import BACKENDS, CLAUDE_MODELS, DEEPSEEK_MODELS, find_models, model_label

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config

BACKEND_LABELS = {
    "google": "Google (free)",
    "mymemory": "MyMemory (free)",
    "local": "Local (offline)",
    "deepl": "DeepL",
    "claude": "Claude",
    "deepseek": "DeepSeek",
    "none": "None (show Chinese)",
}
DOT = {"ok": "#2fb344", "paused": "#8a8a8a", "busy": "#e6a23c", "error": "#d03b3b"}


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
        self._source_desc = ""
        self._scan = ""
        from ..version import VERSION

        self.setWindowTitle(f"Subtitle Translator {VERSION}")
        self.setMinimumWidth(460)
        self._build()
        self._apply_on_top(cfg.window.always_on_top, show=False)
        self._msg_timer = QTimer(self, singleShot=True, timeout=lambda: self.message.setText(""))
        self.refresh()

    # ================================================================ layout
    def _build(self) -> None:
        hk = self.cfg.hotkeys
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # status line
        self.status = QLabel()
        self.status.setTextFormat(Qt.RichText)
        root.addWidget(self.status)

        # current subtitle panel
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setStyleSheet("#panel { background: #1e1f22; border-radius: 8px; }"
                            "QLabel { color: #f2f2f2; background: transparent; }")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(14, 10, 14, 10)
        pl.setSpacing(4)
        self.src = QLabel()
        self.src.setTextFormat(Qt.PlainText)  # text off the screen: "<b>" in it is not formatting
        self.src.setWordWrap(True)
        self.src.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f = QFont("Microsoft YaHei")
        f.setPixelSize(15)
        self.src.setFont(f)
        self.src.setStyleSheet("color: #b9bbbe;")
        self.dst = QLabel()
        self.dst.setTextFormat(Qt.PlainText)
        self.dst.setWordWrap(True)
        self.dst.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f2 = QFont("Segoe UI")
        f2.setPixelSize(19)
        f2.setWeight(QFont.DemiBold)
        self.dst.setFont(f2)
        self.dst.setMinimumHeight(52)
        self.dst.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        self.meta = QLabel()
        self.meta.setStyleSheet("color: #8e9297; font-size: 11px;")
        pl.addWidget(self.src)
        pl.addWidget(self.dst)
        pl.addWidget(self.meta)
        root.addWidget(panel)
        self._show_waiting()

        # buttons
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.b_run = QPushButton(clicked=lambda: self.ctl.toggle_run())
        self.b_debug = QPushButton("Show all text", checkable=True, clicked=lambda: self.ctl.toggle_debug())
        self.b_lock = QPushButton("Lock to subtitles", clicked=lambda: self.ctl.lock())
        self.b_unlock = QPushButton("Unlock", clicked=lambda: self.ctl.unlock())
        self.b_overlay = QPushButton("Overlay", checkable=True, clicked=lambda: self.ctl.toggle_overlay())
        self.b_move = QPushButton("Move overlay", checkable=True, clicked=lambda: self.ctl.toggle_move())
        tips = [(self.b_run, hk.toggle_run), (self.b_debug, hk.toggle_debug), (self.b_lock, hk.lock_region),
                (self.b_unlock, hk.unlock_region), (self.b_overlay, hk.toggle_overlay), (self.b_move, hk.move_overlay)]
        for i, (b, key) in enumerate(tips):
            b.setToolTip(key.upper())
            b.setMinimumHeight(30)
            grid.addWidget(b, i // 3, i % 3)
        root.addLayout(grid)

        # dropdowns
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)
        self.c_source = QComboBox()
        self.c_source.activated.connect(self._source_chosen)
        self.c_backend = QComboBox()
        for b in BACKENDS:
            self.c_backend.addItem(BACKEND_LABELS.get(b, b), b)
        self.c_backend.activated.connect(lambda i: self.ctl.set_backend(self.c_backend.itemData(i)))
        self.c_model = QComboBox()
        self.c_model.activated.connect(self._model_chosen)
        self.c_overlay = QComboBox()
        self.c_overlay.addItem("Bottom of the screen", "fixed")
        self.c_overlay.addItem("On the subtitle (covers the Chinese)", "subtitle")
        self.c_overlay.activated.connect(lambda i: self.ctl.set_overlay_mode(self.c_overlay.itemData(i)))
        form.addWidget(QLabel("Capture"), 0, 0)
        form.addWidget(self.c_source, 0, 1, 1, 3)
        form.addWidget(QLabel("Translator"), 1, 0)
        form.addWidget(self.c_backend, 1, 1)
        form.addWidget(QLabel("Model"), 1, 2)
        form.addWidget(self.c_model, 1, 3)
        self.cb_transparent = QCheckBox("Transparent background")
        self.cb_transparent.setToolTip("No black box behind the translation, just outlined text")
        self.cb_transparent.toggled.connect(lambda on: self.ctl.set_transparent(on))
        form.addWidget(QLabel("Overlay"), 2, 0)
        form.addWidget(self.c_overlay, 2, 1, 1, 2)
        form.addWidget(self.cb_transparent, 2, 3)
        self.c_danmaku = QComboBox()
        self.c_danmaku.addItem("Auto-detect", "auto")
        self.c_danmaku.addItem("Off (faster: no waiting for a second look)", "off")
        self.c_danmaku.addItem("On (always wait for a second look)", "on")
        self.c_danmaku.setToolTip("With no danmaku on screen, captions can be shown one scan sooner")
        self.c_danmaku.activated.connect(lambda i: self.ctl.set_danmaku(self.c_danmaku.itemData(i)))
        form.addWidget(QLabel("Danmaku"), 3, 0)
        form.addWidget(self.c_danmaku, 3, 1, 1, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        root.addLayout(form)

        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #c27c0e;")
        root.addWidget(self.message)

        # footer
        foot = QHBoxLayout()
        self.cb_top = QCheckBox("Stay on top")
        self.cb_top.setChecked(self.cfg.window.always_on_top)
        self.cb_top.toggled.connect(self._on_top_toggled)
        foot.addWidget(self.cb_top)
        foot.addStretch(1)
        foot.addWidget(QPushButton("Settings...", clicked=lambda: self.ctl.open_settings()))
        foot.addWidget(QPushButton("Hide to tray", clicked=self.hide))
        foot.addWidget(QPushButton("Quit", clicked=lambda: self.ctl.quit()))
        root.addLayout(foot)

        hint = QLabel(f"Hotkeys: {hk.toggle_run.upper()} pause · {hk.toggle_debug.upper()} show all text · "
                      f"{hk.lock_region.upper()} lock · {hk.unlock_region.upper()} unlock · "
                      f"{hk.toggle_overlay.upper()} overlay · {hk.quit.upper()} quit")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8e9297; font-size: 11px;")
        root.addWidget(hint)

    # ============================================================ window
    def place_initially(self) -> None:
        pos = self.cfg.window.position
        self.adjustSize()
        if pos and len(pos) == 2 and QGuiApplication.screenAt(self._pt(pos)) is not None:
            self.move(int(pos[0]), int(pos[1]))
        else:  # right-hand side of the primary screen, out of the way of a left-aligned player
            g = QGuiApplication.primaryScreen().availableGeometry()
            self.move(g.right() - self.width() - 40, g.top() + (g.height() - self.height()) // 3)

    @staticmethod
    def _pt(pos):
        from PySide6.QtCore import QPoint
        return QPoint(int(pos[0]) + 20, int(pos[1]) + 20)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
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
        p = self.pos()
        self.cfg.set("window.position", [p.x(), p.y()])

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
        """state: ok | paused | busy | error"""
        self._state, self._state_text = state, text
        self._render_status()

    def set_source_desc(self, desc: str) -> None:
        self._source_desc = desc
        self._render_status()

    def set_scan(self, ms: float | None, boxes: int | None) -> None:
        self._scan = "" if ms is None else f"scan {ms:.0f} ms · {boxes} text boxes"
        self._render_status()

    def _render_status(self) -> None:
        parts = [f"<b>{html.escape(self._state_text, quote=False)}</b>"]
        if self._source_desc:
            parts.append(html.escape(self._source_desc, quote=False))  # has the window's title in it
        if self._scan and self._state == "ok":
            parts.append(self._scan)
        dot = DOT.get(self._state, DOT["busy"])
        self.status.setText(f"<span style='color:{dot}; font-size:16px;'>●</span>&nbsp; " + " · ".join(parts))

    def show_message(self, text: str, seconds: float = 10.0) -> None:
        self.message.setText(text)
        self._msg_timer.start(int(seconds * 1000))

    def _show_waiting(self) -> None:
        self.src.setText("")
        self.dst.setText("Waiting for a subtitle...")
        self.dst.setStyleSheet("color: #8e9297;")
        self.meta.setText("")

    def set_subtitle(self, src: str) -> None:
        self.src.setText(src)
        self.dst.setStyleSheet("color: #8e9297;")
        self.dst.setText("translating...")
        self.meta.setText("")

    def set_translation(self, src: str, out: str, err: str, backend: str, seconds: float | None) -> None:
        self.src.setText(src)
        if err:
            self.dst.setStyleSheet("color: #ff8a80;")
            self.dst.setText(f"Translation failed: {err}")
        else:
            self.dst.setStyleSheet("color: #f2f2f2;")
            self.dst.setText(out)
        took = "cached" if seconds is not None and seconds < 0.05 else (f"{seconds:.1f} s" if seconds else "")
        self.meta.setText(" · ".join(x for x in (backend, took, time.strftime("%H:%M:%S")) if x))

    def set_cleared(self) -> None:
        self.dst.setStyleSheet("color: #8e9297;")  # keep the last line readable, but dimmed

    # ================================================================ refresh
    def refresh(self) -> None:
        ctl, c = self.ctl, self.cfg
        pipe = ctl.pipeline
        self.b_run.setText("Resume" if pipe.paused else "Pause")
        self.b_debug.setChecked(pipe.debug)
        self.b_lock.setEnabled(not pipe.locked)
        self.b_unlock.setEnabled(pipe.locked)
        self.b_overlay.setChecked(not ctl.overlay.user_hidden)
        self.b_overlay.setText("Overlay on" if not ctl.overlay.user_hidden else "Overlay off")
        self.b_move.setChecked(ctl.overlay.move_mode)
        self.b_move.setText("Save position" if ctl.overlay.move_mode else "Move overlay")
        following = c.overlay.position_mode == "subtitle"
        self.b_move.setEnabled(not following)
        self.b_move.setToolTip("Not used while the overlay follows the subtitle" if following
                               else self.cfg.hotkeys.move_overlay.upper())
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
        win_label = "Window..." + (f"  ({c.capture.window_title[:40]})" if c.capture.source == "window" else "")
        self.c_source.addItem(win_label, ("window", 0))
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
        self.refresh()  # snap the combo back if a picker was cancelled

    def _model_chosen(self, index: int) -> None:
        model = self.c_model.itemData(index) or self.c_model.itemText(index)
        if self.cfg.translate.backend == "claude":
            self.ctl.set_claude_model(model)
        elif self.cfg.translate.backend == "deepseek":
            self.ctl.set_deepseek_model(model)
        elif self.cfg.translate.backend == "local":
            self.ctl.set_local_model(model)
