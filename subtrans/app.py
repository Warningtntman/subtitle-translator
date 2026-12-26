"""Application entry point: wires the pipeline, translator, overlays, tray and hotkeys.

    python run.py                    # tray app with overlay
    python run.py --selftest 20      # headless: capture + OCR + translate for 20 s, print events
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
import threading
import time
from pathlib import Path

from .config import ROOT, Config, load_config
from .dedupe import normalize
from .translate import (BACKENDS, CLAUDE_MODELS, DEEPSEEK_MODELS, TranslationCache, TranslationService,
                        create_translator, find_models, model_label)
from .version import VERSION, version_on_disk

log = logging.getLogger("subtrans")


def setup_logging(level: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level.upper())
    fh = logging.handlers.RotatingFileHandler(ROOT / "subtrans.log", maxBytes=2_000_000, backupCount=1, encoding="utf-8")
    fh.setFormatter(fmt)
    root.handlers[:] = [fh]
    if sys.stderr is not None:  # no console when started from the shortcut (pythonw)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.handlers.append(sh)
    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "anthropic", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ===================================================================== selftest
def run_selftest(cfg: Config, seconds: float) -> int:
    """Headless run: no overlay, prints subtitle + translation events."""
    from . import win32
    from .pipeline import Pipeline

    win32.set_dpi_aware()
    events: list[tuple[float, str, str]] = []
    t0 = time.monotonic()
    done = threading.Event()

    def on_translation(src: str, out: str, err: str | None) -> None:
        events.append((time.monotonic() - t0, "translation", f"{src} -> {out or '[' + str(err) + ']'}"))
        print(f"[{time.monotonic() - t0:6.1f}s] TRANSLATION  {src}  ->  {out or err}", flush=True)

    svc = TranslationService(create_translator(cfg.translate), TranslationCache(ROOT / cfg.translate.cache_file,
                             cfg.translate.cache_size), on_translation, cfg.translate.context_lines)

    def on_subtitle(text: str, kind: str, rect=None, slot: int = 0) -> None:
        if kind == "move":
            return
        events.append((time.monotonic() - t0, kind, text))
        if kind == "new":
            print(f"[{time.monotonic() - t0:6.1f}s] SUBTITLE [{slot}] {text}", flush=True)
            svc.submit(text, slot)
        else:
            print(f"[{time.monotonic() - t0:6.1f}s] (cleared [{slot}])", flush=True)
            svc.withdraw(slot)

    def on_status(s: str) -> None:
        print(f"[{time.monotonic() - t0:6.1f}s] status: {s}", flush=True)

    pipe = Pipeline(cfg, on_subtitle, on_status=on_status, on_prefetch=svc.prefetch)
    pipe.start()
    pipe.ready.wait(60)
    t_start = time.monotonic()
    ticks = 0
    last = None
    while time.monotonic() - t_start < seconds and not done.is_set():
        time.sleep(0.25)
        if pipe.last_result is not None and pipe.last_result is not last:
            last = pipe.last_result
            ticks += 1
    pipe.stop()
    time.sleep(2.5)  # let a pending translation finish
    svc.close()
    subs = [e for e in events if e[1] == "new"]
    trans = [e for e in events if e[1] == "translation"]
    print(f"\nselftest: {len(subs)} subtitle changes, {len(trans)} translations in {seconds:.0f}s")
    return 0


def caption_order(rects: list) -> list[int]:
    """Reading order of the captions on screen (indices into ``rects``; a rect is (x0, y0, x1,
    y1, ...) or None): top to bottom, then left to right. Vertical captions (columns) are read
    right to left, the way vertical Chinese is written ("今日的胜负：" before "阿米娅胜利")."""
    def vertical(r) -> bool:
        return r is not None and (r[3] - r[1]) >= 1.5 * max(r[2] - r[0], 1)

    idx = list(range(len(rects)))
    if len(idx) > 1 and all(vertical(rects[i]) for i in idx):
        return sorted(idx, key=lambda i: -rects[i][2])
    return sorted(idx, key=lambda i: (rects[i][1], rects[i][0]) if rects[i] else (0, 0))


# ===================================================================== GUI app
def run_gui(cfg: Config, debug_view: bool = False, start_in_tray: bool = False) -> int:
    from PySide6.QtCore import QObject, Qt, QTimer, Signal
    from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox, QSystemTrayIcon

    from . import win32
    from .hotkeys import HotkeyThread
    from .pipeline import DebugSnapshot, Pipeline
    from .ui.control_window import BACKEND_LABELS, ControlWindow
    from .ui.debug_overlay import DebugOverlay
    from .ui.overlay import SubtitleOverlay
    from .ui.region_select import RegionSelector
    from .ui.settings_dialog import SettingsDialog

    if sys.platform == "win32":
        # own taskbar identity, so Windows shows our icon instead of grouping us under Python
        import ctypes
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SubtitleTranslator.App")
        except (AttributeError, OSError):
            pass

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Subtitle Translator")

    # Single instance: if one is already running, ask it to show its window and exit.
    import getpass

    from PySide6.QtNetwork import QLocalServer, QLocalSocket

    server_name = f"SubtitleTranslator-{getpass.getuser()}"
    probe = QLocalSocket()
    probe.connectToServer(server_name)
    if probe.waitForConnected(300):
        probe.write(b"show")
        probe.flush()
        probe.waitForBytesWritten(300)
        probe.disconnectFromServer()
        print("Subtitle Translator is already running; brought its window to the front.")
        return 0
    QLocalServer.removeServer(server_name)  # clear a stale socket left by a crash
    instance_server = QLocalServer()
    instance_server.listen(server_name)

    def make_icon(active: bool) -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor("#00A1D6") if active else QColor("#777777"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(2, 2, 60, 60, 14, 14)
        f = QFont("Microsoft YaHei")
        f.setPixelSize(42)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(pm.rect(), Qt.AlignCenter, "字")
        p.end()
        return QIcon(pm)

    icon_file = ROOT / "assets" / "icon.ico"
    app.setWindowIcon(QIcon(str(icon_file)) if icon_file.exists() else make_icon(True))

    class Controller(QObject):
        subtitle_sig = Signal(str, str, object, int)
        translation_sig = Signal(str, str, str)
        debug_sig = Signal(object)
        status_sig = Signal(str)
        hotkey_sig = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.overlay = SubtitleOverlay(cfg.overlay, cfg.capture.monitor)
            self.overlay.position_changed.connect(self._save_overlay_pos)
            hk = cfg.hotkeys
            self.debug_view = DebugOverlay(cfg.overlay.debug_font_size, hk.lock_region.upper(), hk.unlock_region.upper())
            self._last_status = ""
            # caption slot -> {"src", "rect", "out" (None while translating), "err", "prev", "t0"}
            self.captions: dict[int, dict] = {}
            self._extra_overlays: list[SubtitleOverlay] = []  # one more box per extra caption
            self.window = None
            self._early_notes: list[str] | None = []  # for the user, from before there is a window or tray icon

            self.translation_sig.connect(self.on_translation)
            self.subtitle_sig.connect(self.on_subtitle)
            self.debug_sig.connect(self.on_debug)
            self.status_sig.connect(self.on_status)
            self.hotkey_sig.connect(self.on_hotkey)

            self.service = TranslationService(
                self._make_translator(), TranslationCache(ROOT / cfg.translate.cache_file, cfg.translate.cache_size),
                lambda s, o, e: self.translation_sig.emit(s, o, e or ""), cfg.translate.context_lines)
            self.pipeline = Pipeline(cfg, lambda t, k, r, s: self.subtitle_sig.emit(t, k, r, s),
                                     lambda snap: self.debug_sig.emit(snap), lambda s: self.status_sig.emit(s),
                                     on_prefetch=self.service.prefetch)

            self.tray = QSystemTrayIcon(make_icon(True))
            self.tray.setToolTip(f"Subtitle Translator {VERSION}")
            self.tray.activated.connect(self._tray_activated)
            self._build_menu()
            self.tray.show()

            import mss
            with mss.MSS() as sct:
                mons = [(i, f"{i} ({m['width']}x{m['height']})") for i, m in enumerate(sct.monitors) if i > 0]
            self.window = ControlWindow(self, cfg, mons)
            self.window.set_status("busy", "Loading OCR models...")
            self.window.place_initially()
            if cfg.window.show_on_start and not start_in_tray:
                self.window.show()

            self.hotkeys = HotkeyThread({
                "toggle_run": hk.toggle_run, "toggle_debug": hk.toggle_debug, "lock_region": hk.lock_region,
                "unlock_region": hk.unlock_region, "toggle_overlay": hk.toggle_overlay,
                "move_overlay": hk.move_overlay, "quit": hk.quit,
            }, lambda name: self.hotkey_sig.emit(name))
            self.hotkeys.start()
            self.hotkeys.wait_ready()
            if self.hotkeys.failed:
                self.notify("Some hotkeys could not be registered (in use elsewhere): " + ", ".join(self.hotkeys.failed))

            self.pipeline.start()
            # if capture exclusion fails, black out the overlay area before OCR instead
            self._mask_timer = QTimer(self)
            self._mask_timer.timeout.connect(self._tick)
            self._mask_timer.start(500)
            # tell the user when a newer version has been written to disk (needs a restart)
            self._told_version = ""
            self._version_timer = QTimer(self)
            self._version_timer.timeout.connect(self._check_version)
            self._version_timer.start(20000)
            # keep translations and settings on disk without waiting for Quit (shutdown, crash)
            self._save_timer = QTimer(self)
            self._save_timer.timeout.connect(self.save_now)
            self._save_timer.start(60000)
            app.aboutToQuit.connect(self.save_now)
            if not self.window.isVisible():
                self.notify(f"Running in the tray. Click the 字 icon for the control window; "
                            f"{hk.quit.upper()} = quit")
            notes, self._early_notes = self._early_notes, None
            if notes:  # in one message: each one replaces the last
                self.notify("\n".join(notes))

        # ----------------------------------------------------------- helpers
        def _make_translator(self):
            try:
                tr = create_translator(self.cfg.translate)
                ok, why = tr.available()
                if not ok:
                    self.notify(f"Translator '{self.cfg.translate.backend}' not available: {why}")
                return tr
            except Exception as e:  # noqa: BLE001
                log.exception("translator init failed")
                self.notify(f"Translator init failed: {e}")
                from .translate import NoopTranslator
                return NoopTranslator()

        def notify(self, msg: str) -> None:
            if self._early_notes is not None:
                self._early_notes.append(msg)
                return
            log.info(msg)
            if self.window is not None and self.window.isVisible():
                self.window.show_message(msg)
            elif hasattr(self, "tray") and self.tray.isVisible():
                self.tray.showMessage("Subtitle Translator", msg, QSystemTrayIcon.Information, 4000)

        def _tray_activated(self, reason) -> None:
            if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
                if self.window.isVisible() and self.window.isActiveWindow():
                    self.window.hide()
                else:
                    self.window.bring_up()

        def show_window(self) -> None:
            self.window.bring_up()

        def _tick(self) -> None:
            self._update_masks()
            r = self.pipeline.last_result
            if r is not None and r.ocr_ran and r.timings and self.window is not None:
                self.window.set_scan(r.timings.get("total", 0) * 1000, len(r.boxes))

        def _check_version(self) -> None:
            disk = version_on_disk()
            if disk and disk != VERSION and disk != self._told_version:
                self._told_version = disk
                msg = f"Version {disk} is ready (running {VERSION}). Restart the app to use it."
                log.info(msg)
                if self.window is not None and self.window.isVisible():
                    self.window.show_message(msg, seconds=3600)
                    self.window.setWindowTitle(f"Subtitle Translator {VERSION} - restart for {disk}")
                else:
                    self.notify(msg)

        def _save_overlay_pos(self, cx: int, bottom: int) -> None:
            self.cfg.set("overlay.position", [cx, bottom])
            self.cfg.save_state()
            self.notify("Overlay position saved")

        def _update_masks(self) -> None:
            rects = []
            for w in (*self.overlays(), self.window):
                if w is not None and w.isVisible() and not w.capture_excluded:
                    from .ui.geometry import logical_to_phys
                    g = w.geometry()
                    x0, y0 = logical_to_phys(g.left(), g.top())
                    x1, y1 = logical_to_phys(g.right(), g.bottom())
                    rects.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
            self.pipeline.set_mask_rects(rects)

        # ------------------------------------------------------------ events
        def _logical_target(self, rect):
            """Screen-physical subtitle rect -> (QRectF in logical px, line height in logical px)."""
            if rect is None:
                return None, 0.0
            from .ui.geometry import phys_rect_to_logical, screen_for_phys
            x0, y0, x1, y1, lh = rect
            dpr = screen_for_phys((x0 + x1) / 2, (y0 + y1) / 2).devicePixelRatio()
            return phys_rect_to_logical(x0, y0, x1, y1), lh / dpr

        def overlays(self) -> list:
            return [self.overlay, *self._extra_overlays]

        def _ordered(self) -> list[dict]:
            """Captions in reading order: top to bottom, then left to right (columns right to left)."""
            caps = list(self.captions.values())
            return [caps[i] for i in caption_order([c["rect"] for c in caps])]

        def _render(self) -> None:
            self._show_captions()
            self._update_masks()  # now, not at the next tick: a scan could read the new text meanwhile

        def _show_captions(self) -> None:
            """Put the current translations on screen. Following the subtitles: one box over each
            caption. Fixed position: all of them stacked in the one box, top caption first."""
            caps = self._ordered()
            if self.overlay.follow_mode_active() and not self.overlay.move_mode:
                while len(self._extra_overlays) < len(caps) - 1:
                    ov = SubtitleOverlay(self.cfg.overlay, self.cfg.capture.monitor)
                    ov.user_hidden = self.overlay.user_hidden
                    self._extra_overlays.append(ov)
                for i, ov in enumerate(self.overlays()):
                    if i >= len(caps) or caps[i]["out"] is None:
                        ov.set_subtitle("")  # never show the previous line's English over a new line
                        continue
                    c = caps[i]
                    target, lh = self._logical_target(c["rect"])
                    if c["err"]:
                        ov.set_subtitle(c["src"], f"translation failed: {c['err'][:80]}", target, lh)
                    else:
                        ov.set_subtitle(c["out"], c["src"], target, lh)
                return
            for ov in self._extra_overlays:
                ov.set_subtitle("")
            # fixed: until a slot's new line is translated, keep its previous translation up
            lines, origs = [], []
            for c in caps:
                if c["out"] is not None:
                    lines.append(c["src"] if c["err"] else c["out"])
                    origs.append(c["src"])
                elif c["prev"]:
                    lines.append(c["prev"][1])
                    origs.append(c["prev"][0])
            err = next((c["err"] for c in caps if c["err"]), "")
            orig = "\n".join(origs)
            self.overlay.set_subtitle("\n".join(lines), f"translation failed: {err[:80]}" if err else orig)

        def on_subtitle(self, text: str, kind: str, rect=None, slot: int = 0) -> None:
            if kind == "clear":
                self.captions.pop(slot, None)
                self.service.withdraw(slot)
                self._render()
                if not self.captions:
                    self.window.set_cleared()
                return
            if kind == "move":  # the same line: the translation only has to follow it
                if slot in self.captions:
                    self.captions[slot]["rect"] = rect
                    self._render()
                return
            log.info("subtitle: %s", text)
            old = self.captions.get(slot)
            prev = (old["src"], old["out"]) if old and old["out"] else (old["prev"] if old else None)
            self.captions[slot] = {"src": text, "rect": rect, "out": None, "err": "", "prev": prev,
                                   "t0": time.monotonic()}
            self.window.set_subtitle("\n".join(c["src"] for c in self._ordered()))
            self._render()
            self.service.submit(text, slot)

        def on_translation(self, src: str, out: str, err: str) -> None:
            # matched like the cache: an early translation of a first reading ("你好，世界！")
            # answers the confirmed one ("你好世界") too
            key = normalize(src)
            # (a failed one too: after a translator switch the new translator is asked again)
            hit = [c for c in self.captions.values() if normalize(c["src"]) == key and (c["out"] is None or c["err"])]
            if not hit:
                return  # that caption has moved on already
            secs = time.monotonic() - hit[0]["t0"]
            for c in hit:
                c["out"], c["err"] = out, err
            self._render()
            caps = [c for c in self._ordered() if c["out"] is not None]
            src_all = "\n".join(c["src"] for c in caps)
            out_all = "\n".join(c["out"] for c in caps if not c["err"])
            c = self.cfg.translate
            label = BACKEND_LABELS.get(c.backend, c.backend)
            if c.backend == "google" and out and self.service.cache.get(self.service.translator.cache_tag, src) is None:
                label = BACKEND_LABELS["mymemory"]  # Google didn't answer: it is saved as MyMemory's
            elif c.backend == "claude":
                label += f" {c.claude.model}"
            elif c.backend == "deepseek":
                label += f" {c.deepseek.model}"
            elif c.backend == "local":
                label += f" {model_label(c.local.model, detail=False)}"
            self.window.set_translation(src_all, out_all, err, label, secs)

        def on_debug(self, snap: DebugSnapshot) -> None:
            if self.pipeline.debug:
                self.debug_view.set_snapshot(snap)

        def on_status(self, s: str) -> None:
            # answers to a key press are shown every time ("can't lock yet" twice in a row too)
            if s == self._last_status and not s.startswith(("locked", "unlocked", "can't", "already")):
                return
            self._last_status = s
            self.tray.setToolTip(f"Subtitle Translator {VERSION} - {s}"[:127])
            w = self.window
            if s.startswith("loading"):
                w.set_status("busy", "Loading OCR models...")
            elif s == "running":
                if self.pipeline.paused:
                    w.set_status("paused", "Paused")
                else:
                    w.set_status("ok", "Running")
            elif s.startswith(("OCR failed", "scanning failed", "pipeline crashed")):
                w.set_status("error", s)
                self.notify(s)
            elif s.startswith(("locked", "unlocked", "can't", "already", "Fast capture unavailable")):
                self.notify(s)
                self._refresh_menu()
            else:  # a description of the capture source, e.g. "monitor 1 (locked)"
                w.set_source_desc(s)
            log.info("status: %s", s)

        def on_hotkey(self, name: str) -> None:
            {"toggle_run": self.toggle_run, "toggle_debug": self.toggle_debug, "lock_region": self.lock,
             "unlock_region": self.unlock, "toggle_overlay": self.toggle_overlay,
             "move_overlay": self.toggle_move, "quit": self.quit}[name]()

        # ----------------------------------------------------------- actions
        def toggle_run(self) -> None:
            paused = not self.pipeline.paused
            self.pipeline.set_paused(paused)
            self.tray.setIcon(make_icon(not paused))
            if paused:
                self.window.set_status("paused", "Paused")
            else:
                self.window.set_status("ok", "Running")
            if not self.window.isVisible():
                self.notify("Paused" if paused else "Resumed")
            self._refresh_menu()

        def lock(self) -> None:
            self.pipeline.lock()

        def unlock(self) -> None:
            self.pipeline.unlock()

        def toggle_debug(self) -> None:
            on = not self.pipeline.debug
            self.pipeline.set_debug(on)
            if on:
                self.debug_view.show()
                if not self.debug_view.capture_excluded:
                    self.notify("Warning: this Windows version can't hide the debug view from capture; "
                                "labels may be OCR'd")
            else:
                self.debug_view.hide()
                self.debug_view.snap = None
            self._refresh_menu()

        def toggle_overlay(self) -> None:
            hidden = not self.overlay.user_hidden
            for ov in self.overlays():
                ov.set_user_hidden(hidden)
            self._refresh_menu()

        def set_overlay_mode(self, mode: str) -> None:
            self.cfg.set("overlay.position_mode", mode)
            self.cfg.save_state()
            if mode == "subtitle":
                if self.overlay.move_mode:
                    self.overlay.set_move_mode(False)
                if not self.overlay.follow_mode_active():
                    self.notify("'On the subtitle' needs overlay.hide_from_capture: true in config.yaml; "
                                "staying at the fixed position")
                else:
                    self.notify("The translation will now cover the original subtitle")
            self._render()
            self._refresh_menu()

        def clear_cache(self, parent=None) -> None:
            """Forget saved translations after asking (lines are translated again next time)."""
            n = len(self.service.cache)
            if n == 0:
                self.notify("The translation cache is already empty")
                return
            parent = parent or (self.window if self.window is not None and self.window.isVisible() else None)
            answer = QMessageBox.question(
                parent, "Clear translation cache",
                f"Delete {n} saved translation{'s' if n != 1 else ''}?\n\n"
                "Lines are translated again the next time they appear.")
            if answer != QMessageBox.Yes:
                return
            cleared = self.service.clear_cache()
            self.notify(f"Translation cache cleared ({cleared} line{'s' if cleared != 1 else ''})")

        def set_danmaku(self, mode: str) -> None:
            """auto = detect danmaku | off = there is none (captions count on first sight) | on = always wait."""
            self.cfg.set("heuristics.danmaku", mode)
            self.cfg.save_state()
            self.notify({"auto": "Danmaku: detected automatically",
                         "off": "Danmaku off: captions show one scan sooner",
                         "on": "Danmaku on: captions wait for a second look"}.get(mode, mode))
            self._refresh_menu()

        def set_transparent(self, on: bool) -> None:
            """No background box behind the translation, just outlined text."""
            self.cfg.set("overlay.transparent_bg", bool(on))
            self.cfg.save_state()
            for ov in self.overlays():
                ov.update()
            self._refresh_menu()

        def toggle_move(self) -> None:
            if self.overlay.follow_mode_active() and not self.overlay.move_mode:
                self.notify("The overlay is following the subtitle; switch to the fixed position to move it")
                return
            self.overlay.set_move_mode(not self.overlay.move_mode)
            if self.overlay.move_mode:
                self.notify(f"Drag the overlay, then press {self.cfg.hotkeys.move_overlay.upper()} "
                            f"or 'Save position' to save")
            self._refresh_menu()

        def set_source_screen(self, monitor: int) -> None:
            self.cfg.set("capture.source", "screen")
            self.cfg.set("capture.monitor", monitor)
            for ov in self.overlays():
                ov.set_monitor(monitor)
            self._source_changed()

        def pick_window(self) -> None:
            wins = [t for _, t in win32.list_windows()]
            if not wins:
                return
            title, ok = QInputDialog.getItem(self.window, "Capture window", "Window to scan for subtitles:", wins, 0, False)
            if ok and title:
                self.cfg.set("capture.source", "window")
                self.cfg.set("capture.window_title", title)
                self._source_changed()

        def pick_region(self) -> None:
            self._selector = RegionSelector()
            self._selector.selected.connect(self._region_chosen)
            self._selector.start()

        def _region_chosen(self, l: int, t: int, w: int, h: int) -> None:
            self.cfg.set("capture.source", "region")
            self.cfg.set("capture.region", [l, t, w, h])
            self._source_changed()

        def _source_changed(self) -> None:
            self.cfg.set("lock.locked_rect", None)
            self.pipeline.reset()
            self.cfg.save_state()
            self.notify(f"Capture source: {self.cfg.capture.source}")
            self._refresh_menu()

        def set_backend(self, name: str) -> None:
            self.cfg.set("translate.backend", name)
            self._translator_changed()

        def set_claude_model(self, model: str) -> None:
            self.cfg.set("translate.claude.model", model)
            self.cfg.set("translate.backend", "claude")
            self._translator_changed()

        def set_local_model(self, model: str) -> None:
            self.cfg.set("translate.local.model", model)
            self.cfg.set("translate.backend", "local")
            self._translator_changed()

        def set_deepseek_model(self, model: str) -> None:
            self.cfg.set("translate.deepseek.model", model)
            self.cfg.set("translate.backend", "deepseek")
            self._translator_changed()

        def _translator_changed(self) -> None:
            self.service.set_translator(self._make_translator())
            self.cfg.save_state()
            t = self.cfg.translate
            self.notify(f"Translator: {t.backend}" + (f" ({model_label(t.local.model, detail=False)})"
                                                     if t.backend == "local" else ""))
            self._refresh_menu()

        def open_settings(self) -> None:
            import mss
            with mss.MSS() as s:
                mons = [f"{i}: {m['width']}x{m['height']}" + (" (primary)" if m.get("is_primary") else "")
                        for i, m in enumerate(s.monitors) if i > 0]
            dlg = SettingsDialog(self.cfg, mons, self.window if self.window.isVisible() else None,
                                 cache_lines=lambda: len(self.service.cache), clear_cache=self.clear_cache)
            monitor = self.cfg.capture.monitor
            if dlg.exec():
                changed = dlg.apply()
                if self.cfg.capture.monitor != monitor:  # interval and method apply on the next scan
                    for ov in self.overlays():
                        ov.set_monitor(self.cfg.capture.monitor)
                    if self.cfg.capture.source == "screen":
                        self.cfg.set("lock.locked_rect", None)  # a band on the old monitor
                    self.pipeline.reset()
                if changed["translator"]:
                    self.service.set_translator(self._make_translator())
                if changed["overlay"]:
                    for ov in self.overlays():
                        ov.apply_style()
                self.cfg.save_state()
                self._refresh_menu()

        def save_now(self) -> None:
            self.service.cache.save()  # only writes when something changed
            self.cfg.save_state()

        def quit(self) -> None:
            log.info("quitting")
            self.window.prepare_quit()
            self.cfg.save_state()
            self.hotkeys.stop()
            self.pipeline.stop()
            self.service.close()
            # A line still being translated keeps the process alive for a few seconds. Starting the app
            # again in that time found it "already running", and nothing opened. (Not earlier: the new
            # one reads the settings and translations saved just now.)
            instance_server.close()
            self.tray.hide()
            app.quit()

        # -------------------------------------------------------------- menu
        def _build_menu(self) -> None:
            m = QMenu()
            self.menu = m
            hk = self.cfg.hotkeys
            act_show = QAction("Open control window", m, triggered=self.show_window)
            f = act_show.font()
            f.setBold(True)
            act_show.setFont(f)
            m.addAction(act_show)
            m.addSeparator()
            self.act_run = QAction(f"Pause\t{hk.toggle_run.upper()}", m, triggered=self.toggle_run)
            self.act_debug = QAction(f"Show all text (debug)\t{hk.toggle_debug.upper()}", m, checkable=True,
                                     triggered=self.toggle_debug)
            self.act_lock = QAction(f"Lock region to subtitles\t{hk.lock_region.upper()}", m,
                                    triggered=self.lock)
            self.act_unlock = QAction(f"Unlock (scan whole source)\t{hk.unlock_region.upper()}", m,
                                      triggered=self.unlock)
            self.act_overlay = QAction(f"Show overlay\t{hk.toggle_overlay.upper()}", m, checkable=True,
                                       triggered=self.toggle_overlay)
            self.act_move = QAction(f"Move overlay\t{hk.move_overlay.upper()}", m, triggered=self.toggle_move)
            self.act_follow = QAction("Overlay on the subtitle (covers it)", m, checkable=True,
                                      triggered=lambda on: self.set_overlay_mode("subtitle" if on else "fixed"))
            self.act_transparent = QAction("Transparent background", m, checkable=True, triggered=self.set_transparent)
            for a in (self.act_run, self.act_debug, self.act_lock, self.act_unlock, self.act_overlay, self.act_move,
                      self.act_follow, self.act_transparent):
                m.addAction(a)
            m.addSeparator()

            src = m.addMenu("Capture source")
            self.src_menu = src
            m.addSeparator()
            dm_menu = m.addMenu("Danmaku")
            self.danmaku_group = QActionGroup(dm_menu)
            self.danmaku_actions = {}
            for mode, label in (("auto", "Auto-detect"), ("off", "Off (faster)"), ("on", "On (always wait)")):
                a = QAction(label, dm_menu, checkable=True, triggered=lambda _=False, x=mode: self.set_danmaku(x))
                self.danmaku_group.addAction(a)
                dm_menu.addAction(a)
                self.danmaku_actions[mode] = a
            m.addSeparator()
            trm = m.addMenu("Translator")
            self.tr_group = QActionGroup(trm)
            self.tr_actions = {}
            for b in BACKENDS:
                a = QAction(b, trm, checkable=True, triggered=lambda _=False, b=b: self.set_backend(b))
                self.tr_group.addAction(a)
                trm.addAction(a)
                self.tr_actions[b] = a
            trm.addSeparator()
            cm = trm.addMenu("Claude model")
            self.claude_actions = {}
            for model in CLAUDE_MODELS:
                a = QAction(model, cm, checkable=True, triggered=lambda _=False, x=model: self.set_claude_model(x))
                cm.addAction(a)
                self.claude_actions[model] = a
            dm = trm.addMenu("DeepSeek model")
            self.ds_actions = {}
            for model in DEEPSEEK_MODELS:
                a = QAction(model, dm, checkable=True, triggered=lambda _=False, x=model: self.set_deepseek_model(x))
                dm.addAction(a)
                self.ds_actions[model] = a
            lm = trm.addMenu("Local model")
            self.local_actions = {}
            for model in find_models():
                a = QAction(model_label(model), lm, checkable=True, triggered=lambda _=False, x=model: self.set_local_model(x))
                lm.addAction(a)
                self.local_actions[model] = a
            m.addAction(QAction("Settings...", m, triggered=self.open_settings))
            m.addAction(QAction("Clear translation cache...", m, triggered=lambda: self.clear_cache()))
            m.addSeparator()
            m.addAction(QAction(f"Quit\t{hk.quit.upper()}", m, triggered=self.quit))
            self.tray.setContextMenu(m)
            self._refresh_menu()

        def _refresh_menu(self) -> None:
            c = self.cfg
            self.act_run.setText(("Resume" if self.pipeline.paused else "Pause") + f"\t{c.hotkeys.toggle_run.upper()}")
            self.act_debug.setChecked(self.pipeline.debug)
            self.act_overlay.setChecked(not self.overlay.user_hidden)
            self.act_follow.setChecked(c.overlay.position_mode == "subtitle")
            self.act_transparent.setChecked(bool(c.overlay.transparent_bg))
            for mode, a in self.danmaku_actions.items():
                a.setChecked(str(c.heuristics.danmaku).lower() == mode)
            self.act_move.setEnabled(c.overlay.position_mode != "subtitle")
            self.act_lock.setEnabled(not self.pipeline.locked)
            self.act_unlock.setEnabled(self.pipeline.locked)
            for b, a in self.tr_actions.items():
                a.setChecked(c.translate.backend == b)
            for mdl, a in self.claude_actions.items():
                a.setChecked(c.translate.claude.model == mdl)
            for mdl, a in self.ds_actions.items():
                a.setChecked(c.translate.deepseek.model == mdl)
            for mdl, a in self.local_actions.items():
                a.setChecked(c.translate.backend == "local" and c.translate.local.model == mdl)
            sm = self.src_menu
            sm.clear()
            import mss
            with mss.MSS() as s:
                mons = s.monitors
            for i, mon in enumerate(mons):
                if i == 0:
                    continue
                a = QAction(f"Whole screen {i} ({mon['width']}x{mon['height']})", sm, checkable=True,
                            triggered=lambda _=False, i=i: self.set_source_screen(i))
                a.setChecked(c.capture.source == "screen" and c.capture.monitor == i)
                sm.addAction(a)
            a = QAction("Window..." + (f"  [{c.capture.window_title[:30]}]" if c.capture.source == "window" else ""),
                        sm, checkable=True, triggered=self.pick_window)
            a.setChecked(c.capture.source == "window")
            sm.addAction(a)
            a = QAction("Drag-select region...", sm, checkable=True, triggered=self.pick_region)
            a.setChecked(c.capture.source == "region")
            sm.addAction(a)
            if self.window is not None:
                self.window.monitors = [(i, f"{i} ({m['width']}x{m['height']})") for i, m in enumerate(mons) if i > 0]
                self.window.refresh()

    ctl = Controller()

    def _second_instance() -> None:
        conn = instance_server.nextPendingConnection()
        if conn is not None:
            conn.disconnected.connect(conn.deleteLater)
        ctl.show_window()

    instance_server.newConnection.connect(_second_instance)
    if debug_view:
        QTimer.singleShot(0, ctl.toggle_debug)
    code = app.exec()
    return code


# ======================================================================== main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-time burnt-in Chinese subtitle translator")
    ap.add_argument("--config", type=Path, help="config file (default: config.yaml next to run.py)")
    ap.add_argument("--selftest", type=float, metavar="SECONDS", help="headless run for N seconds, print events")
    ap.add_argument("--translator", choices=BACKENDS, help="override translate.backend for this run")
    ap.add_argument("--debug-log", action="store_true", help="verbose logging")
    ap.add_argument("--no-state", action="store_true", help="ignore state.json (use config.yaml only); settings changed in this run aren't saved")
    ap.add_argument("--debug-view", action="store_true", help="start with 'show all text' debug mode on")
    ap.add_argument("--tray", action="store_true", help="start hidden in the tray (no control window)")
    ap.add_argument("--version", action="version", version=f"Subtitle Translator {VERSION}")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, use_state=not args.no_state)
    setup_logging("DEBUG" if args.debug_log else cfg.log_level)
    log.info("Subtitle Translator %s starting", VERSION)
    if args.translator:
        cfg.translate.backend = args.translator
    if args.selftest:
        return run_selftest(cfg, args.selftest)
    return run_gui(cfg, debug_view=args.debug_view, start_in_tray=args.tray)
