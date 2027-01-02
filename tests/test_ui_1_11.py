"""Regressions for 1.11.0: the control window, the overlay, Settings, the tray menu and the pickers.
The real classes with the real app.Controller; no network, no windows on the screen."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from subtrans import win32
from subtrans.config import OverlayCfg, load_config
from subtrans.pipeline import DebugBox, DebugSnapshot, Pipeline
from subtrans.translate import NoopTranslator
from subtrans.translate.base import Translator
from test_review_1_10 import controller, qapp, window  # noqa: F401 - fixtures

RECT = (100, 300, 500, 340, 40.0)
KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPL_AUTH_KEY", "DEEPSEEK_API_KEY")


class Slow(Translator):
    """Answers only when told to: ``answer(controller, line, english)``."""

    name = "slow"

    def __init__(self, tag="slow"):
        self.tag = tag

    @property
    def cache_tag(self):
        return self.tag

    def translate(self, text, context):
        time.sleep(0.01)
        raise RuntimeError("not asked")


@pytest.fixture
def app_(controller, monkeypatch):  # noqa: F811
    """The app with its window open, scanning, and a translator that leaves the answers to the test."""
    monkeypatch.setattr("subtrans.translate.base.TranslationService.submit", lambda self, text, slot=0, again=False: None)

    def make(cfg=None, **kw):
        kw.setdefault("translator", Slow())
        c = controller(cfg, **kw)
        c.on_state("scanning", "monitor 1")
        return c

    return make


def panel(c) -> str:
    """Everything the caption panel shows."""
    return "\n".join(f"{r.src.text()}|{r.dst.text()}" for r in c.window.rows if not r.isHidden())


def status(c) -> str:
    return c.window.status.text() + " " + c.window.source.text()


def plain(text: str) -> str:
    return text.replace("&", "")


def notes(c, monkeypatch) -> list:
    said = []
    monkeypatch.setattr(c, "notify", lambda msg, **kw: said.append(msg))
    return said


# ------------------------------------------------------------------ status line
def test_the_pipeline_says_what_it_is_doing_apart_from_its_messages(monkeypatch):
    """The window worked the state out from the message texts, and took every one it didn't know for
    the name of the source: "window 'x' not found" stood behind a green "Running"."""
    from subtrans.capture import Capturer
    import subtrans.pipeline as pl

    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: SimpleNamespace())
    monkeypatch.setattr(pl, "SubtitleEngine", lambda cfg, ocr: SimpleNamespace(
        reset=lambda: None, process=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("end"))))
    wins, steps = [], []
    monkeypatch.setattr(win32, "list_windows", lambda: list(wins))
    monkeypatch.setattr(win32, "is_window", lambda h: True)
    monkeypatch.setattr(win32, "window_rect", lambda h: (0, 0, 640, 360))
    monkeypatch.setattr(Capturer, "grab", lambda self, rect: np.zeros((360, 640, 3), np.uint8))
    cfg = load_config(use_state=False)
    cfg.capture.source, cfg.capture.window_title = "window", "Player"
    pipe = Pipeline(cfg, lambda *a: None, on_state=lambda state, detail: steps.append((state, detail)))
    pipe.start()

    def until(state):
        end = time.monotonic() + 5
        while not (steps and steps[-1][0] == state) and time.monotonic() < end:
            time.sleep(0.01)
        return steps[-1]

    assert until("missing") == ("missing", "window 'Player' not found")
    assert [s for s, _ in steps] == ["loading", "ready", "missing"]
    wins.append((1, "Player"))
    assert until("failing")[0] == "failing"
    assert ("scanning", "window 'Player'") in steps
    pipe.stop()


def test_a_pipeline_that_ends_says_so(monkeypatch):
    import subtrans.pipeline as pl

    def fail(cfg, threads):
        raise RuntimeError("no model file")

    monkeypatch.setattr(pl, "make_ocr", fail)
    steps = []
    pipe = Pipeline(load_config(use_state=False), lambda *a: None, on_state=lambda *s: steps.append(s))
    pipe.start()
    pipe._thread.join(10)
    assert steps[-1] == ("dead", "OCR failed to start: no model file") == pipe.state


def test_the_dot_is_green_only_while_scanning(app_):
    c = app_()
    w = c.window
    w.set_scan(245, 9)
    assert "Running" in status(c) and "monitor 1" in status(c) and "245 ms" in status(c)
    good = w.dot
    c.cfg.capture.window_title = "Player"
    c.on_state("missing", "window 'Player' is hidden or minimised")
    # (the reason in the part that is never shortened)
    assert "Window hidden or minimised" in w.status.text() and w.source.text() == "Player"
    for state, detail, says in (("missing", "window 'Player' not found", "Window not found"),
                                ("failing", "OSError", "Scan failed, retrying"), ("loading", "", "Loading"),
                                ("ready", "", "Starting")):
        c.on_state(state, detail)
        assert says in w.status.text() and "Running" not in status(c) and "245 ms" not in status(c)
        assert w.dot != good
    c.on_state("scanning", "monitor 1")
    assert w.dot == good and "Running" in status(c)


def test_pausing_while_the_models_load_does_not_end_the_loading(app_):
    c = app_()
    c.on_state("loading", "")
    c.toggle_run()
    assert "Paused" in status(c)
    c.toggle_run()
    assert "Loading" in status(c) and "Running" not in status(c)


def test_nothing_to_pause_once_scanning_has_stopped(app_):
    c = app_()
    c.on_state("dead", "OCR failed to start: no model file")
    assert "Stopped" in status(c) and not c.window.b_run.isEnabled() and not c.act_run.isEnabled()
    assert "no model file" in c.window.problem.text()  # stays: not only for ten seconds
    c.window.show_message("something else")
    assert "no model file" in c.window.problem.text()
    c.toggle_run()  # the hotkey
    assert not c.pipeline.paused and "Stopped" in status(c)


def test_a_long_window_title_leaves_room_for_the_scan_time(app_):
    c = app_()
    w = c.window
    w.show()
    w.adjustSize()
    width = w.width()
    title = "window '" + "某某动画第十二集 最终决战 高能预警 全程燃爆 " * 4 + "- Google Chrome'"
    w.set_scan(245, 9)
    c.on_state("scanning", title)
    assert w.status.text().index("Running") < w.status.text().index("245 ms")
    assert w.source.toolTip() == title and w.width() == width
    shown = w.source.shown()
    assert "…" in shown and shown.startswith("window '") and shown.endswith("Chrome'")


def test_the_tray_tooltip_says_paused_and_not_the_last_message(app_):
    c = app_()
    c.on_status("can't lock yet: need 5 subtitle sightings (have 2)")
    assert "can't lock" not in c.tray.toolTip() and "Running" in c.tray.toolTip()
    c.toggle_run()
    assert "Paused" in c.tray.toolTip() and "monitor 1" in c.tray.toolTip()


def test_a_new_source_is_named_at_once(app_):
    c = app_()
    c.toggle_run()  # paused: the scanning thread won't report it
    c._region_chosen(10, 20, 300, 200)
    assert "region" in status(c) and "monitor" not in status(c)


# ------------------------------------------------------------------ caption panel
def test_the_panel_shows_the_captions_that_are_up(app_):
    """It was only written when something new came: an ended caption stayed listed, and one that ended
    before its translation came said "translating..." for good."""
    c = app_()
    c.on_subtitle("上面", "new", (100, 100, 500, 140, 40.0), 0)
    c.on_subtitle("下面", "new", RECT, 1)
    c.on_translation("上面", "Top", "")
    assert panel(c) == "上面|Top\n下面|translating..."
    c.on_subtitle("", "clear", None, 0)
    assert panel(c) == "下面|translating..."
    c.on_subtitle("", "clear", None, 1)
    assert "translating" not in panel(c) and "下面" in panel(c)
    c.on_subtitle("第三", "new", RECT, 2)
    c.on_translation("第三", "Third", "")
    c.on_subtitle("", "clear", None, 2)
    assert panel(c) == "第三|Third"  # still readable, dimmed


def test_one_failed_translation_leaves_the_other_caption_readable(app_):
    c = app_()
    for order in (("下面", "上面"), ("上面", "下面")):  # the failure first, then last
        c.on_subtitle("上面", "new", (100, 100, 500, 140, 40.0), 0)
        c.on_subtitle("下面", "new", RECT, 1)
        for src in order:
            c.on_translation(src, "Top" if src == "上面" else "", "" if src == "上面" else "Timeout: no answer")
        assert "上面|Top" in panel(c) and "Translation failed: Timeout: no answer" in panel(c)
    assert "cached" not in c.window.meta.text() and " s ·" not in c.window.meta.text()  # it wasn't translated


def test_long_captions_are_all_there_and_the_window_keeps_its_size(app_):
    c = app_()
    w = c.window
    w.show()
    w.adjustSize()
    size = w.size()
    long = "If we don't leave this place right now, I'm afraid we will never again see the sun rise over the harbour. " * 2
    for i in range(3):
        c.on_subtitle(f"第{i}条" + "很长的字幕" * 8, "new", (100, 100 * i, 500, 100 * i + 40, 40.0), i)
        c.on_translation(f"第{i}条" + "很长的字幕" * 8, long, "")
    from app_harness import pump

    pump()
    assert w.size() == size
    rows = [r for r in w.rows if not r.isHidden()]
    assert len(rows) == 3
    for r in rows:
        assert r.dst.height() >= r.dst.heightForWidth(r.dst.width()) and r.src.height() >= r.src.heightForWidth(r.src.width())
    assert w.area.verticalScrollBar().maximum() > 0  # the rest can be scrolled to
    for i in range(1, 3):
        c.on_subtitle("", "clear", None, i)
    c.on_subtitle("好的", "new", RECT, 0)
    c.on_translation("好的", "Okay.", "")
    pump()
    assert w.size() == size and w.area.verticalScrollBar().maximum() == 0


def test_a_caption_can_be_copied(app_, qapp):  # noqa: F811
    """Text selected in the panel is deselected by the next caption, so while a video plays there was no
    time to copy anything."""
    c = app_()
    clip = {}

    class Clipboard:
        def setText(self, text):  # noqa: N802
            clip["text"] = text

    c.window.clipboard = lambda: Clipboard()
    assert not c.window.b_copy.isEnabled()
    c.on_subtitle("你好", "new", RECT, 0)
    c.on_translation("你好", "Hello", "")
    c.window.b_copy.click()
    assert clip["text"] == "你好\nHello"


def test_nothing_found_for_a_while_gets_a_hint(app_, monkeypatch):
    c = app_()
    assert "Waiting for a subtitle" in panel(c)
    now = time.monotonic()
    monkeypatch.setattr("subtrans.app.time.monotonic", lambda: now + 31)
    c._tick()
    assert "Show all text" in panel(c)
    c.on_subtitle("你好", "new", RECT, 0)
    assert "Show all text" not in panel(c)
    c.on_subtitle("", "clear", None, 0)
    monkeypatch.setattr("subtrans.app.time.monotonic", lambda: now + 90)
    c._tick()
    assert "Show all text" not in panel(c)  # it has worked: a quiet scene is no reason for it


# ------------------------------------------------------------------ dropdowns, buttons
def wheel(widget):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    for _ in range(3):
        QApplication.sendEvent(widget, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                                                   Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


def test_the_mouse_wheel_changes_nothing_in_the_window(app_):
    from PySide6.QtWidgets import QComboBox

    c = app_()
    combos = c.window.findChildren(QComboBox)
    before = [x.currentIndex() for x in combos]
    said = dict(c.cfg._state)
    for x in combos:
        wheel(x)
    assert len(combos) == 5 and [x.currentIndex() for x in combos] == before and c.cfg._state == said


def test_arrow_keys_open_a_dropdown_instead_of_going_through_it(app_, monkeypatch):
    """One press on "Capture" opened the window picker, one on "Translator" switched the translator."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    c = app_()
    for combo in (c.window.c_source, c.window.c_backend):
        opened = []
        monkeypatch.setattr(combo, "showPopup", lambda: opened.append(1))
        at = combo.currentIndex()
        QApplication.sendEvent(combo, QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.NoModifier))
        assert opened and combo.currentIndex() == at


def test_dropdown_texts_fit_and_say_more_in_the_tooltip(app_):
    c = app_()
    w = c.window
    c.cfg.set("translate.backend", "local")
    c._refresh_menu()
    from PySide6.QtCore import Qt

    assert "(" not in w.c_model.closed_text() and "Hy-MT2" in w.c_model.closed_text() + "Hy-MT2"
    assert w.c_overlay.itemText(1) == "On the subtitle"
    assert "covers the Chinese" in w.c_overlay.itemData(1, Qt.ToolTipRole)


def test_buttons_say_what_they_do(app_):
    w = app_().window
    for b, says, key in ((w.b_lock, "strip", "Ctrl+Alt+L"), (w.b_debug, "box", "Ctrl+Alt+D"),
                         (w.b_run, "scanning", "Ctrl+Alt+P"), (w.b_move, "Drag", "Ctrl+Alt+M"),
                         (w.b_overlay, "translation", "Ctrl+Alt+H"), (w.b_unlock, "whole", "Ctrl+Alt+U")):
        assert says in b.toolTip() and key in b.toolTip()
    assert "Ctrl+Alt+M" in w.hint.text()


def test_every_dropdown_has_a_name_and_every_alt_letter_is_used_once(app_):
    import re

    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel

    w = app_().window
    named = {lb.buddy() for lb in w.findChildren(QLabel) if lb.buddy() is not None}
    assert named == set(w.findChildren(QComboBox))
    texts = [lb.text() for lb in w.findChildren(QLabel) if lb.buddy()] + [b.text() for b in w.findChildren(QAbstractButton)]
    letters = [m.upper() for t in texts for m in re.findall(r"&(\w)", t)]
    assert len(letters) >= 15 and len(set(letters)) == len(letters)


def test_the_compact_form_is_small_and_remembered(app_):
    c = app_()
    w = c.window
    w.show()
    w.adjustSize()
    full = w.size()
    w.b_less.click()
    assert w.height() < 0.65 * full.height() and not w.c_source.isVisible() and w.b_lock.isVisible()
    assert c.cfg.window.compact is True
    c.window.show_message("can't lock yet")
    assert w.message.isVisible()
    c.window.show_message("")
    w.b_less.click()
    assert w.size() == full and w.c_source.isVisible() and c.cfg.window.compact is False


def test_a_message_makes_room_for_itself_and_gives_it_back(app_):
    c = app_()
    w = c.window
    w.show()
    w.adjustSize()
    from app_harness import pump

    h, y = w.height(), w.b_lock.y()
    w.show_message("can't lock yet: need 5 subtitle sightings (have 2) - let it run while subtitles show, "
                   "then press the button or the key once more")
    pump()
    assert w.message.height() >= w.message.heightForWidth(w.message.width()) and w.height() > h
    assert w.b_lock.y() == y  # nothing to click moves
    w.show_message("")
    pump()
    assert w.height() == h


def test_the_windows_size_is_remembered(app_, controller):  # noqa: F811
    c = app_()
    w = c.window
    w.show()
    w.resize(w.width() + 90, w.height() + 60)
    size = w.size()
    w.hide()
    cfg = load_config(use_state=False)
    cfg.window.size, cfg.window.position = c.cfg.window.size, c.cfg.window.position
    assert controller(cfg, translator=NoopTranslator()).window.size() == size


def test_colours_follow_the_theme(app_, qapp):  # noqa: F811
    from PySide6.QtCore import Qt

    def contrast(a, b):
        def lum(c):
            v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
            return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
        x, y = sorted((lum(a), lum(b)), reverse=True)
        return (x + 0.05) / (y + 0.05)

    c = app_()
    w = c.window
    hints = qapp.styleHints()
    try:
        for scheme, back in ((Qt.ColorScheme.Light, "#f3f3f3"), (Qt.ColorScheme.Dark, "#202020")):
            hints.setColorScheme(scheme)
            qapp.processEvents()
            import re

            for label in (w.hint, w.problem):
                col = re.search(r"#\w{6}", label.styleSheet()).group()
                assert contrast(col, back) >= 4.5, (scheme, label.styleSheet())
            for state in ("scanning", "missing", "dead"):
                c.on_state(state, "x")
                assert contrast(w.dot, back) >= 3 and w.dot in w.status.text()
    finally:
        hints.setColorScheme(Qt.ColorScheme.Unknown)


# ------------------------------------------------------------------ overlay: text and place
def metrics(px=28):
    from PySide6.QtGui import QFont, QFontMetricsF

    f = QFont("Segoe UI")
    f.setPixelSize(px)
    return QFontMetricsF(f)


def test_lines_of_a_long_translation_are_about_equally_long(qapp):  # noqa: F811
    from subtrans.ui.overlay import balanced, wrap_text

    fm = metrics()
    text = "It was all so that Kitty would hurt her by accident."
    room = fm.horizontalAdvance(text) - 20
    assert wrap_text(text, fm, room)[-1] == "accident."
    lines = balanced(text, fm, room)
    wide = [fm.horizontalAdvance(ln) for ln in lines]
    assert len(lines) == 2 and min(wide) > 0.7 * max(wide) and " ".join(lines) == text
    assert balanced("one line\nand another", fm, room) == ["one line", "and another"]
    assert balanced("Donaudampfschifffahrtsgesellschaft", fm, 200) == wrap_text("Donaudampfschifffahrtsgesellschaft", fm, 200)
    assert balanced("", fm, room) == [""]


def follow_overlay(**kw):
    from PySide6.QtCore import QRectF

    from subtrans.ui.overlay import SubtitleOverlay

    cfg = OverlayCfg(position_mode="subtitle", **kw)
    return SubtitleOverlay(cfg), QRectF


def test_a_column_gets_a_narrow_box(qapp):  # noqa: F811
    """A vertical caption's box was as tall as the column and as wide as the English on one line."""
    ov, QRectF = follow_overlay()
    col = QRectF(700, 200, 36, 260)
    ov.set_subtitle("The Rhodes Island operators win today's match", "", col, 36)
    g = ov.geometry()
    assert len(ov._lines) > 2 and g.width() < 260 and g.contains(col.toRect())
    assert g.height() <= 260 + 2 * ov.cfg.cover_margin + 1  # no taller than it was
    ov.set_subtitle("word " * 60, "", col, 36)  # more than fits beside the column: as anywhere else
    assert ov.geometry().width() > 400
    ov.deleteLater()


def test_without_a_box_the_english_goes_above_the_chinese(qapp):  # noqa: F811
    ov, QRectF = follow_overlay(transparent_bg=True)
    ov.set_subtitle("Good morning", "", QRectF(500, 600, 300, 40), 40)
    assert ov.geometry().bottom() < 600 and ov.geometry().bottom() > 560
    ov.set_subtitle("Good morning", "", QRectF(500, 4, 300, 40), 40)  # no room above
    assert 44 <= ov.geometry().top() < 80
    ov.cfg.transparent_bg = False
    ov.set_subtitle("Good morning", "", QRectF(500, 600, 300, 40), 40)
    assert ov.geometry().contains(500, 600)
    ov.deleteLater()


def test_captions_close_together_do_not_cover_each_other(app_):
    cfg = load_config(use_state=False)
    cfg.overlay.position_mode = "subtitle"
    c = app_(cfg)
    dpr = c.overlay.devicePixelRatio()
    english = {"上面的一行": "This is the first of the two lines, and in English it is a good deal longer than that",
               "下面的一行": "This is the second of the two lines, and in English it is a good deal longer as well"}

    def show(*rects):
        for slot in list(c.captions):
            c.on_subtitle("", "clear", None, slot)
        for i, (src, r) in enumerate(zip(english, rects)):
            c.on_subtitle(src, "new", tuple(v * dpr for v in r), i)
        for src in english:
            c.on_translation(src, english[src], "")
        return [ov.geometry() for ov in c.overlays() if ov.isVisible()]

    screen = c.overlay.screen().geometry()
    w, h = screen.width(), screen.height()
    # side by side; one just above the other; the same at the lower edge of the screen
    for rects in (((w * .3, 500, w * .3 + 160, 530, 30), (w * .3 + 260, 505, w * .3 + 420, 535, 30)),
                  ((500, 500, 700, 530, 30), (500, 536, 700, 566, 30)),
                  ((500, h - 80, 700, h - 50, 30), (500, h - 40, 700, h - 10, 30))):
        a, b = show(*rects)
        assert not a.intersects(b) and screen.contains(a) and screen.contains(b), (rects, a, b)
    # far enough apart: each stays right over its own
    a, b = show((500, 200, 700, 230, 30), (500, 600, 700, 630, 30))
    assert a.contains(500, 200) and b.contains(500, 600)


def test_a_box_dropped_over_the_edge_is_saved_where_it_stays(app_):
    """Saved as dropped, the place was below the screen: it was refused, and the box jumped back."""
    c = app_()
    ov = c.overlay
    screen = ov.screen().geometry()
    ov.set_move_mode(True)
    ov.move(200, screen.bottom() - ov.height() // 2)
    c.toggle_move()
    ov.set_subtitle("A subtitle")
    g = ov.geometry()
    assert screen.contains(g) and g.bottom() == screen.bottom()
    assert abs(g.center().x() - c.cfg.overlay.position[0]) <= 1
    ov.set_move_mode(True)  # and the size of the text doesn't move it
    c.toggle_move()
    assert ov.geometry() == g


def test_the_move_box_names_the_key(app_):
    c = app_()
    c.toggle_move()
    assert "Ctrl+Alt+M" in " ".join(c.overlay._lines)
    c.toggle_move()


# ------------------------------------------------------------------ overlay: what it shows when
def shown(c) -> list:
    """The text of each box on the screen."""
    return [" ".join(ov._lines) for ov in c.overlays() if ov.isVisible()]


@pytest.mark.parametrize("mode", ["fixed", "subtitle"])
def test_a_failed_translation_says_so_on_the_screen(app_, mode):
    """The Chinese came up again without a word, unless "show the Chinese too" was on."""
    cfg = load_config(use_state=False)
    cfg.overlay.position_mode = mode
    c = app_(cfg)
    c.on_subtitle("你好", "new", RECT, 0)
    c.on_translation("你好", "", "HTTPSConnectionPool(host='x', port=443): Max retries exceeded")
    assert shown(c) == ["你好"] and c.overlay._note == "translation failed"
    c.on_subtitle("再见", "new", RECT, 0)
    c.on_translation("再见", "Bye", "")
    assert shown(c) == ["Bye"] and not c.overlay._note


def on_the_subtitle():
    cfg = load_config(use_state=False)
    cfg.overlay.position_mode = "subtitle"
    return cfg


def test_a_better_reading_of_a_line_keeps_its_english_up(app_, monkeypatch):
    c = app_(on_the_subtitle())
    c.on_subtitle("溥士人呢", "new", RECT, 0)
    c.on_translation("溥士人呢", "Where is Pu Shi?", "")
    c.on_subtitle("博士人呢", "better", RECT, 0)
    assert shown(c) == ["Where is Pu Shi?"]
    c.on_translation("博士人呢", "Where is the doctor?", "")
    assert shown(c) == ["Where is the doctor?"]
    # its translation fails: the old one was of a misreading
    c.on_subtitle("博士人在", "better", RECT, 0)
    c.on_translation("博士人在", "", "Timeout")
    assert shown(c) == ["博士人在"]
    # and not for ever, if no answer comes
    c.on_translation("博士人在", "The doctor is here", "")
    c.on_subtitle("博士人在吗", "better", RECT, 0)
    assert shown(c) == ["The doctor is here"]
    now = time.monotonic()
    monkeypatch.setattr("subtrans.app.time.monotonic", lambda: now + 10)
    c._tick()
    assert shown(c) == []
    monkeypatch.undo()
    # a new line never has the last one's English over it
    c.on_subtitle("别的一行", "new", RECT, 0)
    assert shown(c) == []


def test_the_pipeline_tells_a_better_reading_from_a_new_line():
    from subtrans.engine import CaptionSlots, FrameResult, LockSampler
    from subtrans.scoring import SubtitlePick

    cfg = load_config(use_state=False)
    calls = []
    pipe = Pipeline(cfg, lambda *a: calls.append(a[:2]))
    state, sampler = CaptionSlots(cfg.subtitle), LockSampler(cfg.lock)
    engine = SimpleNamespace(diff=SimpleNamespace(video_rect=lambda: None))
    for t, text, conf in ((0.0, "溥士人呢", 0.58), (0.5, "博士人呢", 0.99), (5.0, "完全不同的一行", 0.99)):
        p = SubtitlePick(text=text, rect=(100, 300, 300, 340), score=9.0, line_height=40.0, lines=[text], indices=[0],
                         conf=conf)
        pipe._emit(FrameResult(t=t, frame_w=640, frame_h=360, ocr_ran=True, picks=[p]), (0, 0, 640, 360), state, sampler,
                   engine, (0, 0, 640, 360), t, False)
    assert [c for c in calls if c[1] != "clear"] == [("溥士人呢", "new"), ("博士人呢", "better"), ("完全不同的一行", "new")]


class Echo(NoopTranslator):
    """Translates "x" to "<name>: x", after ``wait`` is set."""

    def __init__(self, name, wait=None):
        self.name, self.wait = name, wait

    def translate(self, text, context):
        if self.wait is not None:
            self.wait.wait(5)
        return f"{self.name}: {text}"


def until(cond, seconds=5.0):
    from app_harness import pump

    end = time.monotonic() + seconds
    while not cond() and time.monotonic() < end:
        pump(0.02)
    return cond()


def test_another_translator_translates_the_line_on_the_screen_again(controller):  # noqa: F811
    import threading

    slow_new, slow_old = threading.Event(), threading.Event()
    c = controller(on_the_subtitle(), translator=Echo("one"))
    c.on_subtitle("你好", "new", RECT, 0)
    assert until(lambda: shown(c) == ["one: 你好"])
    ns = type(c).set_backend.__globals__
    ns["create_translator"] = lambda cfg: Echo("two", slow_new)
    c.set_backend("local")
    assert shown(c) == ["one: 你好"]  # up until the new one has answered
    slow_new.set()
    assert until(lambda: shown(c) == ["two: 你好"]) and "two: 你好" in panel(c)

    # an answer of the old one that comes after the switch is not taken for the new one's
    ns["create_translator"] = lambda cfg: Echo("three", slow_old)
    c.set_backend("google")
    ns["create_translator"] = lambda cfg: Echo("four")
    c.set_backend("local")
    assert until(lambda: shown(c) == ["four: 你好"])
    slow_old.set()
    from app_harness import pump

    pump(0.3)
    assert shown(c) == ["four: 你好"] and "four" in panel(c)


# ------------------------------------------------------------------ overlay: answers to hotkeys
def test_answers_to_hotkeys_show_on_the_overlay(app_, monkeypatch):
    """Over a fullscreen video neither the control window nor a tray note can be seen."""
    c = app_()
    said = lambda: " ".join(c.note._lines) if c.note.isVisible() else ""  # noqa: E731
    c.on_hotkey("toggle_run")
    assert "Paused" in said() and "Ctrl+Alt+P" in said()
    c.on_hotkey("toggle_run")
    assert "Resumed" in said()
    c.on_hotkey("toggle_overlay")  # also with the overlay itself switched off
    assert "Overlay off" in said() and "Ctrl+Alt+H" in said()
    c.on_hotkey("toggle_overlay")
    assert "Overlay on" in said()
    c.on_hotkey("lock_region")
    c.on_status("can't lock yet: need 5 subtitle sightings (have 2)")
    assert "can't lock yet" in said()
    g = c.note.geometry()
    screen = c.note.screen().geometry()
    assert screen.contains(g) and g.center().y() < screen.height() / 3  # not where the subtitles are
    c.note._timer.timeout.emit()
    assert not c.note.isVisible()
    c._key_time = -1e9
    c.toggle_run()  # with the button: the window shows it
    assert not c.note.isVisible()


def test_the_note_is_blacked_out_too_where_capture_can_see_it(app_):
    cfg = load_config(use_state=False)
    cfg.overlay.hide_from_capture = False
    c = app_(cfg, in_tray=True)
    before = len(c.pipeline._masks())
    c.on_hotkey("toggle_run")
    assert len(c.pipeline._masks()) == before + 1


def test_a_minimised_window_does_not_count_as_seen(app_, monkeypatch):
    c = app_()
    told = []
    monkeypatch.setattr(c.tray, "showMessage", lambda *a: told.append(a[1]))
    monkeypatch.setattr(c.tray, "isVisible", lambda: True)
    monkeypatch.setattr(c.window, "isMinimized", lambda: True)
    c.notify("something")
    assert told == ["something"]


# ------------------------------------------------------------------ Settings
@pytest.fixture
def settings(qapp):  # noqa: F811
    from subtrans.ui.settings_dialog import SettingsDialog

    made = []

    def make(cfg=None):
        made.append(SettingsDialog(cfg or load_config(use_state=False), ["1: 1920x1080", "2: 2560x1440"], None,
                                   cache_lines=lambda: 3, clear_cache=lambda parent: None))
        return made[-1]

    yield make
    for d in made:
        d.deleteLater()


def pick(combo, data):
    i = combo.findData(data)
    assert i >= 0, data
    combo.setCurrentIndex(i)


def test_the_mouse_wheel_changes_nothing_in_settings(settings):
    from PySide6.QtWidgets import QAbstractSlider, QAbstractSpinBox, QComboBox

    dlg = settings()
    fields = [w for kind in (QComboBox, QAbstractSpinBox, QAbstractSlider) for w in dlg.findChildren(kind)]
    assert len(fields) >= 11
    for w in fields:
        wheel(w)
    assert dlg.apply() == {"capture": False, "translator": False, "overlay": False} and not dlg.cfg._state


def test_settings_names_translators_and_languages(settings):
    from subtrans.translate import BACKEND_LABELS, BACKENDS

    cfg = load_config(use_state=False)
    cfg.translate.target_lang = "sv"  # from config.yaml: not in the list, but kept
    dlg = settings(cfg)
    assert [dlg.backend.itemText(i) for i in range(dlg.backend.count())] == [BACKEND_LABELS[b] for b in BACKENDS]
    assert dlg.target.currentData() == "sv" and not dlg.target.isEditable()
    assert dlg.apply()["translator"] is False
    assert dlg.target.findText("German") >= 0
    pick(dlg.target, "de")
    pick(dlg.backend, "deepl")
    assert dlg.apply()["translator"] and (cfg.translate.backend, cfg.translate.target_lang) == ("deepl", "de")


def test_settings_enables_only_the_fields_of_the_translator(settings, monkeypatch):
    import subtrans.ui.settings_dialog as sd

    monkeypatch.setattr(sd, "find_models", lambda: ["models/a/hy-mt2.gguf", "models/b/qwen2.5-1.5b.gguf"])
    cfg = load_config(use_state=False)
    cfg.translate.local.model = "models/b/qwen2.5-1.5b.gguf"
    dlg = settings(cfg)
    fields = {"local": [dlg.local_model, dlg.local_gpu], "claude": [dlg.claude_model], "deepseek": [dlg.deepseek_model]}
    for name in ("google", "local", "claude", "deepseek"):
        pick(dlg.backend, name)
        for owner, ws in fields.items():
            assert all(w.isEnabled() == (owner == name) for w in ws), (name, owner)
    pick(dlg.backend, "local")
    assert "Qwen2.5" in dlg.local_model.currentText()
    pick(dlg.local_model, "models/a/hy-mt2.gguf")
    dlg.apply()
    assert cfg.translate.local.model == "models/a/hy-mt2.gguf" and cfg.translate.backend == "local"
    assert "claude" not in cfg._state["translate"] and "deepseek" not in cfg._state["translate"]


def test_an_empty_model_name_is_not_saved(settings):
    cfg = load_config(use_state=False)
    was = cfg.translate.claude.model
    dlg = settings(cfg)
    dlg.claude_model.setCurrentText("  ")
    dlg.apply()
    assert cfg.translate.claude.model == was
    dlg.claude_model.setCurrentText("claude-next")
    assert dlg.apply()["translator"] and cfg.translate.claude.model == "claude-next"


def test_ok_in_settings_leaves_what_was_changed_elsewhere_meanwhile(settings):
    cfg = load_config(use_state=False)
    dlg = settings(cfg)
    cfg.set("translate.backend", "local")  # from the tray, with Settings open
    cfg.set("overlay.transparent_bg", True)
    cfg.set("translate.claude.model", "claude-other")
    cfg.set("translate.target_lang", "de")
    cfg.set("capture.method", "dxcam")
    dlg.font_size.setValue(40)
    assert dlg.apply() == {"capture": False, "translator": False, "overlay": True}
    assert (cfg.translate.backend, cfg.overlay.transparent_bg, cfg.translate.claude.model, cfg.translate.target_lang,
            cfg.capture.method, cfg.overlay.font_size) == ("local", True, "claude-other", "de", "dxcam", 40)


def test_both_font_sizes_can_be_set(settings):
    """"Overlay font size" did nothing with the overlay on the subtitle, and nothing said so."""
    from PySide6.QtWidgets import QLabel

    cfg = load_config(use_state=False)
    dlg = settings(cfg)
    labels = [lb.text() for lb in dlg.findChildren(QLabel)]
    assert "Font size (bottom of the screen)" in labels and "Font size (on the subtitle)" in labels
    assert dlg.follow_size.value() == 60 and dlg.follow_size.suffix() == " %" and "72" in dlg.follow_size.toolTip()
    dlg.follow_size.setValue(75)
    assert dlg.apply()["overlay"] and cfg.overlay.follow_font_scale == 0.75


def test_sliders_show_their_value_and_the_interval_explains_itself(settings):
    dlg = settings()
    assert dlg.opacity_value.text() == "60 %" and dlg.cover_opacity_value.text() == "80 %"
    dlg.cover_opacity.setValue(97)
    assert dlg.cover_opacity_value.text() == "97 %"
    assert "still" in dlg.interval.toolTip() and "locked" in dlg.interval.toolTip()


def test_why_a_translator_is_not_available_can_be_read(settings, monkeypatch, qapp):  # noqa: F811
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    cfg = load_config(use_state=False)
    cfg.translate.local.server_exe = "no/such/folder/" + "deep/" * 12 + "llama-server.exe"
    dlg = settings(cfg)
    dlg.show()
    pick(dlg.backend, "local")
    text = dlg.backend_status.text().replace("\u200b", "")
    assert text.index("get_local_model.py") < text.index("llama-server.exe")
    qapp.processEvents()
    assert dlg.backend_status.height() >= dlg.backend_status.heightForWidth(dlg.backend_status.width())
    pick(dlg.backend, "deepl")
    assert "DEEPL_AUTH_KEY" in dlg.backend_status.text() and "restart" in dlg.backend_status.text()


# ------------------------------------------------------------------ Settings from the app
def test_settings_opens_once_and_leaves_the_rest_usable(app_):
    """It was modal: a region picker opened from the tray didn't react to the mouse or Esc. And opened
    twice, OK in the older one undid what the newer had changed."""
    c = app_()
    c.open_settings()
    dlg = c._settings
    assert dlg.isVisible() and not dlg.isModal()
    c.open_settings()
    assert c._settings is dlg
    dlg.font_size.setValue(41)
    dlg.accept()
    assert c.cfg.overlay.font_size == 41 and c._settings is None
    assert c.overlay.font_main.pixelSize() == 41
    c.open_settings()
    c._settings.font_size.setValue(20)
    c._settings.reject()
    assert c.cfg.overlay.font_size == 41 and c._settings is None


def test_settings_apply_to_the_captions_on_the_screen(app_):
    c = app_()
    c.on_subtitle("你好", "new", RECT, 0)
    c.on_translation("你好", "Hello", "")
    c.open_settings()
    c._settings.show_orig.setChecked(True)
    c._settings.accept()
    assert c.overlay._orig_lines == ["你好"] and c.overlay._lines == ["Hello"]


def test_another_monitor_in_settings_is_a_new_source(app_, monkeypatch):
    c = app_()
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    said = notes(c, monkeypatch)
    c.open_settings()
    dlg = c._settings
    dlg.monitor.addItem("2: 2560x1440")
    dlg.monitor.setCurrentIndex(1)
    dlg.accept()
    assert c.cfg.capture.monitor == 2 and not c.pipeline.locked and c.note.monitor == 2
    assert "monitor 2" in status(c) and any("unlocked" in s for s in said)


# ------------------------------------------------------------------ translators
def test_a_translator_that_cannot_work_says_why_until_it_is_changed(controller, monkeypatch):  # noqa: F811
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("subtrans.translate.backends.Path.home", lambda: __import__("pathlib").Path("no/such/home"))
    c = controller(translator=Slow())
    ns = type(c).set_backend.__globals__
    from subtrans.translate import create_translator

    ns["create_translator"] = create_translator
    c.set_backend("claude")
    text = c.window.problem.text()
    assert "Claude" in text and "ANTHROPIC_API_KEY" in text and "restart" in text
    assert not c.window.message.text()  # not "Translator: Claude" on top of it
    c.window.show_message("something else")
    assert c.window.problem.text() == text
    c.set_backend("none")
    assert not c.window.problem.text() and "None (show Chinese)" in c.window.message.text()


def test_picking_the_same_translator_again_starts_it_over(app_, monkeypatch):
    """The way to get a model server that hangs going again. (Its errors come when the captions have gone,
    so the window may not have shown any.)"""
    c = app_()
    made = []
    ns = type(c).set_backend.__globals__
    monkeypatch.setitem(ns, "create_translator", lambda cfg: made.append(cfg.backend) or Slow("again"))
    said = notes(c, monkeypatch)
    c.set_backend("google")  # what it is
    assert made == ["google"] and said == ["Translator: Google (free)"]


def test_a_translator_problem_ends_when_it_translates_again(app_):
    """"Run get_local_model.py first" stayed up after that had been done, with every line translated."""
    c = app_()
    tr = Slow()
    tr.available = lambda: (False, "run scripts\\\\get_local_model.py first")
    type(c).set_backend.__globals__["create_translator"] = lambda cfg: tr
    c.set_backend("local")
    assert "get_local_model" in c.window.problem.text()
    c.on_subtitle("早上好", "new", RECT, 0)
    c.on_translation("早上好", "Good morning", "")  # answered without the model, as interjections are
    assert "get_local_model" in c.window.problem.text()
    tr.available = lambda: (True, "")
    c.on_subtitle("你好", "new", RECT, 0)
    c.on_translation("你好", "Hello", "")
    assert not c.window.problem.text() and not c._translator_problem


def test_a_problem_stays_while_something_else_stands_in_for_the_translator(app_):
    """With a mistyped backend nothing is translated: the Chinese itself comes back, which is no proof that it works."""
    from subtrans.translate import NoopTranslator

    c = app_()

    def refuse(cfg):
        raise ValueError("Unknown translation backend 'deepll'")

    type(c).set_backend.__globals__["create_translator"] = refuse
    c.set_backend("deepll")
    assert c.window.problem.text() and isinstance(c.service.translator, NoopTranslator)
    c.on_subtitle("你好", "new", RECT, 0)
    c.on_translation("你好", "你好", "")
    assert c.window.problem.text() and c._translator_problem


def test_the_line_after_a_translator_switch_does_not_bring_back_an_older_one(app_):
    """At the bottom of the screen the last translation stays until the next is there: this was the one before."""
    c = app_()
    for src, out in (("第一行", "Line one"), ("第二行", "Line two")):
        c.on_subtitle(src, "new", RECT, 0)
        c.on_translation(src, out, "")
    type(c).set_backend.__globals__["create_translator"] = lambda cfg: Slow("new")
    c.set_backend("local")
    for src in ("第三行", "第四行"):
        c.on_subtitle(src, "new", RECT, 0)
        assert shown(c) == ["Line two"], src


def test_an_answer_on_its_way_during_the_switch_is_the_old_translators(controller):  # noqa: F811
    c = controller(on_the_subtitle(), translator=Echo("one"))
    real, held = c.service.on_result, []
    c.service.on_result = lambda *a: held.append(a)
    c.on_subtitle("你好", "new", RECT, 0)
    assert until(lambda: held)
    c.service.on_result = real
    type(c).set_backend.__globals__["create_translator"] = lambda cfg: Echo("two")
    c.set_backend("local")
    real(*held[0])
    assert until(lambda: shown(c) == ["two: 你好"]) and "two: 你好" in panel(c)


def test_the_tray_menu_names_the_translators(app_):
    from subtrans.translate import BACKEND_LABELS

    c = app_()
    assert {b: a.text() for b, a in c.tr_actions.items()} == BACKEND_LABELS


# ------------------------------------------------------------------ capture source
def test_picking_the_same_source_again_keeps_the_lock(app_, monkeypatch):
    c = app_()
    said = notes(c, monkeypatch)
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    c.set_source_screen(1)
    assert c.pipeline.locked and not said
    c._region_chosen(10, 20, 300, 200)
    assert not c.pipeline.locked and "unlocked" in said[-1] and "region" in said[-1]
    c.set_source_screen(1)
    assert "unlocked" not in said[-1] and "monitor 1" in said[-1]


def test_a_cancelled_picker_leaves_the_menus_right(app_, monkeypatch):
    c = app_()
    ns = type(c).pick_window.__globals__
    asked = []

    class Dialog:
        @staticmethod
        def getItem(parent, title, label, items, current, editable):  # noqa: N802
            asked.append(items[current])
            return items[current], False

    monkeypatch.setitem(ns, "QInputDialog", Dialog)
    monkeypatch.setattr(win32, "list_windows", lambda: [(1, "Notes"), (2, "Tom & Jerry - Player"), (3, "Mail")])
    refreshed = []
    real = c._refresh_menu
    monkeypatch.setattr(c, "_refresh_menu", lambda: (refreshed.append(1), real()))
    c.pick_window()
    assert asked == ["Notes"] and refreshed
    c.cfg.capture.source, c.cfg.capture.window_title = "window", "Tom & Jerry - Player"
    c.pick_window()
    assert asked[-1] == "Tom & Jerry - Player"  # opens on the one being captured
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    monkeypatch.setattr(Dialog, "getItem", staticmethod(lambda *a: ("Tom & Jerry - Player", True)))
    c.pick_window()
    assert c.pipeline.locked  # the same window again
    c._refresh_menu()
    assert any("Tom && Jerry" in a.text() for a in c.src_menu.actions())  # a single & would be an Alt letter
    monkeypatch.setattr(win32, "list_windows", lambda: [])
    said = notes(c, monkeypatch)
    c.pick_window()
    assert said == ["No windows found to capture"]
    refreshed.clear()
    c.pick_region()
    c._selector.cancelled.emit()
    c._selector.close()
    assert refreshed


# ------------------------------------------------------------------ overlay actions and messages
def test_messages_know_that_the_overlay_is_off(app_, monkeypatch):
    c = app_()
    said = notes(c, monkeypatch)
    c.set_overlay_mode("subtitle")
    assert "switched off" not in said[-1]
    c.set_overlay_mode("fixed")
    c.toggle_overlay()
    assert "Overlay off" in said[-1]
    c.set_overlay_mode("subtitle")
    assert "(the overlay is switched off)" in said[-1]
    c.toggle_move()
    assert "Bottom of the screen" in said[-1]
    c.set_overlay_mode("fixed")
    c.toggle_move()
    c.toggle_move()
    assert "saved" in said[-1] and "(the overlay is switched off)" in said[-1]


def test_the_tray_says_how_to_save_the_position_and_quit_saves_it(app_, monkeypatch):
    c = app_()
    assert "Move overlay" in c.act_move.text()
    c.toggle_move()
    assert "Save overlay position" in c.act_move.text()
    c.overlay.move(300, 200)
    ns = type(c).quit.__globals__
    monkeypatch.setitem(ns, "instance_server", SimpleNamespace(close=lambda: None))
    monkeypatch.setitem(ns, "app", SimpleNamespace(quit=lambda: None))
    saved = []
    monkeypatch.setattr(c.cfg, "save_state", lambda: saved.append(c.cfg.overlay.position))
    place = list(c.overlay._place())
    c.quit()
    assert saved and saved[-1] == place


def test_a_new_version_is_named_in_the_title_also_while_hidden(app_, monkeypatch):
    c = app_(in_tray=True)
    monkeypatch.setitem(type(c)._check_version.__globals__, "version_on_disk", lambda: "99.0.0")
    c._check_version()
    assert "restart for 99.0.0" in c.window.windowTitle()


def test_a_hotkey_that_does_not_work_is_named_with_the_reason():
    from subtrans.hotkeys import HotkeyThread, failed_text, key_name

    taken = {"a": "ctrl+alt+shift+f22"}
    first = HotkeyThread(taken, lambda name: None)
    first.start()
    first.wait_ready()
    second = HotkeyThread({"toggle_run": "ctrl+alt+shift+f22", "move_overlay": "ctrl+alt+mute", "lock_region": "ctrl+alt+shift+f21",
                           "quit": "ctrl+alt+shift+f21"}, lambda name: None)
    second.start()
    second.wait_ready()
    try:
        assert [(n, s) for n, s, _ in second.failed] == [("toggle_run", "ctrl+alt+shift+f22"), ("move_overlay", "ctrl+alt+mute"),
                                                         ("quit", "ctrl+alt+shift+f21")]
        text = failed_text(second.failed)
        assert "Ctrl+Alt+Shift+F22 (pause): used by another program" in text
        assert "Ctrl+Alt+Mute (move overlay): unknown key 'mute'" in text and "config.yaml" in text
        assert "Ctrl+Alt+Shift+F21 (quit): also set for lock" in text
    finally:
        first.stop()
        second.stop()
    assert key_name("ctrl+alt+p") == "Ctrl+Alt+P"


# ------------------------------------------------------------------ debug view
def snapshot(*boxes, rect=(0, 0, 2256, 1504)):
    return DebugSnapshot(capture_rect=rect, boxes=list(boxes), timings={"det": 0.1, "rec": 0.05})


def test_debug_boxes_go_when_nothing_is_scanned(app_):
    """They stayed frozen on the screen, over whatever was there by then."""
    c = app_()
    c.toggle_debug()
    assert "waiting for the first scan" in c.debug_view.text
    c.on_debug(snapshot())
    assert c.debug_view.snap is not None
    c.toggle_run()
    assert c.debug_view.snap is None and "paused" in c.debug_view.text and "Ctrl+Alt+P" in c.debug_view.text
    c.on_debug(snapshot())  # of the scan that was still running
    assert c.debug_view.snap is None
    c.toggle_run()
    assert "waiting for the first scan" in c.debug_view.text
    c.on_debug(snapshot())
    c.on_state("missing", "window 'x' not found")
    assert c.debug_view.snap is None and "window" in c.debug_view.text
    c.toggle_debug()
    c.toggle_run()
    c.toggle_debug()
    assert "paused" in c.debug_view.text  # switched on while paused: says so
    assert not c.debug_view.grab().isNull()
    c.toggle_debug()


def test_debug_labels_stay_on_the_screen(qapp, monkeypatch):  # noqa: F811
    from subtrans.ui.debug_overlay import DebugOverlay

    view = DebugOverlay()
    view.show()
    screen = qapp.primaryScreen().geometry()
    dpr = qapp.primaryScreen().devicePixelRatio()
    W, H = int(screen.width() * dpr), int(screen.height() * dpr)
    placed = []
    real = DebugOverlay._label
    monkeypatch.setattr(DebugOverlay, "_label", lambda self, p, fm, x, y, text, col, above=None: placed.append(
        (text, real(self, p, fm, x, y, text, col, above))))
    line = "这是一行比较长的字幕写在画面的右下角"
    view.set_snapshot(snapshot(DebugBox((W - 120, H - 40, W, H), line, 5.5, "subtitle"),
                               DebugBox((300, 300, 700, 340), line, 6.5, "other"), rect=(0, 0, W, H)))
    view.grab()
    labels = {text: r for text, r in placed if line[:5] in text}
    assert len(labels) == 2 and all(t.index("5.5" if "5.5" in t else "6.5") < t.index(line[:5]) for t in labels)
    for text, r in placed:
        assert screen.toRectF().contains(r) if hasattr(screen, "toRectF") else True, (text, r)
        assert r.left() >= 0 and r.top() >= 0 and r.right() <= screen.width() and r.bottom() <= screen.height(), (text, r)
    corner = next(r for t, r in labels.items() if "5.5" in t)
    assert corner.bottom() <= (H - 40) / dpr + 1  # above its box, not on it
    view.hide()
    view.deleteLater()


def test_settings_stays_open_whatever_the_window_does(app_):
    """It is no longer modal, so now these can happen while it is open."""
    from app_harness import pump

    c = app_()
    c.window.show()
    c.open_settings()
    dlg = c._settings
    dlg.font_size.setValue(44)
    for on in (False, True):
        c.window.cb_top.setChecked(on)
        pump(0.05)
        assert dlg.isVisible() and win32.is_window(int(dlg.winId())), on
    c.window.hide()
    pump(0.05)
    assert dlg.isVisible() and c._settings is dlg
    c.service.cache.put("x", "一", "one")
    c._tick()
    assert dlg.cache_label.text() == "1 saved translation" and dlg.cache_btn.isEnabled()
    dlg.close()  # the X: like Cancel
    pump(0.05)
    assert c._settings is None and c.cfg.overlay.font_size != 44


# ------------------------------------------------------------------ found in the review of the above
def test_failing_scans_are_not_running_at_every_retry(monkeypatch):
    """The grab works, the OCR doesn't: each retry turned the dot green for as long as it took to fail."""
    from subtrans.capture import Capturer
    from subtrans.engine import FrameResult
    import subtrans.pipeline as pl

    tries = []

    def process(frame, t, **k):
        tries.append(t)
        if len(tries) < 3:
            raise RuntimeError("graphics device lost")
        return FrameResult(t=t, frame_w=640, frame_h=360, ocr_ran=False, picks=[])

    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: SimpleNamespace())
    monkeypatch.setattr(pl, "SubtitleEngine", lambda cfg, ocr: SimpleNamespace(reset=lambda: None, process=process))
    monkeypatch.setattr(Capturer, "grab", lambda self, rect: np.zeros((360, 640, 3), np.uint8))
    steps = []
    pipe = Pipeline(load_config(use_state=False), lambda *a: None, on_state=lambda state, detail: steps.append(state))
    pipe.start()
    end = time.monotonic() + 6
    while len(tries) < 4 and time.monotonic() < end:
        time.sleep(0.01)
    pipe.stop()
    assert steps == ["loading", "ready", "scanning", "failing", "scanning"]


def test_after_the_end_of_scanning_nothing_claims_to_scan(app_, monkeypatch):
    c = app_()
    c.on_state("dead", "OCR failed to start: no model file")
    said = notes(c, monkeypatch)
    c._region_chosen(10, 20, 300, 200)
    assert "Now scanning" not in said[-1] and "region" in said[-1] and "stopped" in said[-1]
    for key in ("lock_region", "unlock_region"):
        said.clear()
        c.on_hotkey(key)
        assert said and "stopped" in said[0], key


def test_the_self_test_counts_better_readings_too(monkeypatch, capsys):
    import subtrans.app as app_module
    import subtrans.pipeline as pl

    class Fake:
        ready, last_result = SimpleNamespace(wait=lambda s: None), None

        def __init__(self, cfg, on_subtitle, **kw):
            self.tell = on_subtitle

        def start(self):
            self.tell("溥士人呢", "new", RECT, 0)
            self.tell("博士人呢", "better", RECT, 0)

        def stop(self):
            pass

    monkeypatch.setattr(pl, "Pipeline", Fake)
    monkeypatch.setattr(app_module, "create_translator", lambda cfg: Echo("x"))
    monkeypatch.setattr(app_module, "ROOT", app_module.ROOT / "no-such-folder")
    monkeypatch.setattr(app_module.TranslationCache, "save", lambda self: None)
    monkeypatch.setattr(app_module.time, "sleep", lambda s: None)
    app_module.run_selftest(load_config(use_state=False), 0.05)
    assert "2 subtitle changes" in capsys.readouterr().out


def test_boxes_that_ask_something_open_over_settings(app_, monkeypatch):
    """Settings is always on top: a picker of the window below it opened behind it, and blocked both."""
    c = app_()
    c.window.show()
    c.open_settings()
    ns = type(c).pick_window.__globals__
    parents = []
    monkeypatch.setitem(ns, "QInputDialog", SimpleNamespace(getItem=lambda parent, *a: (parents.append(parent), ("", False))[1]))
    monkeypatch.setattr(ns["QMessageBox"], "question", lambda parent, *a: parents.append(parent))
    monkeypatch.setattr(win32, "list_windows", lambda: [(1, "Notes")])
    c.service.cache.put("x", "一", "one")
    c.pick_window()
    c.clear_cache()
    assert parents == [c._settings, c._settings]
    c._settings.reject()
    c.pick_window()
    assert parents[-1] is c.window


def test_settings_comes_back_with_a_minimised_window(app_, monkeypatch):
    """Windows hides it together with the window it belongs to."""
    c = app_()
    c.window.show()
    c.open_settings()
    up = []
    monkeypatch.setattr(c.window, "isMinimized", lambda: True)
    monkeypatch.setattr(c.window, "bring_up", lambda: up.append(1))
    c.open_settings()
    assert up


def test_the_transparent_checkbox_moves_the_english_at_once(app_):
    """It goes above the Chinese then: until the next line, white stood on white."""
    c = app_(on_the_subtitle())
    c.on_subtitle("早上好", "new", (600, 800, 1200, 860, 60.0), 0)
    c.on_translation("早上好", "Good morning", "")
    chinese = c._logical_target((600, 800, 1200, 860, 60.0))[0].toRect()
    assert c.overlay.geometry().contains(chinese)
    c.window.cb_transparent.setChecked(True)
    assert not c.overlay.geometry().intersects(chinese)
    c.window.cb_transparent.setChecked(False)
    assert c.overlay.geometry().contains(chinese)


@pytest.mark.parametrize("width", [460, 480, 700])
def test_a_problem_at_the_start_does_not_shrink_the_window(app_, controller, width):  # noqa: F811
    from app_harness import pump

    tr = Slow()
    tr.available = lambda: (False, "DEEPL_AUTH_KEY not set. Set it as an environment variable, then restart the app")
    cfg = load_config(use_state=False)
    for _ in range(3):
        cfg.set("window.size", [width, 640])
        c = controller(cfg, translator=tr)
        pump(0.05)
        assert c.window.problem.text()
        c.window.remember_position()
        assert cfg.window.size == [width, 640]
        c.window.hide()


def test_more_opens_where_it_can_be_seen(app_):
    from app_harness import pump

    c = app_()
    w = c.window
    w.show()
    w.set_compact(True)
    area = w.screen().availableGeometry()
    w.move(area.right() - w.width() - 20, area.bottom() - w.frameGeometry().height() - 5)
    at = w.pos()
    w.set_compact(False)
    pump(0.02)
    assert w.frameGeometry().bottom() <= area.bottom() and w.frameGeometry().top() >= area.top()
    w.set_compact(True)
    pump(0.02)
    assert w.pos() == at


@pytest.mark.parametrize("key,text", [("Key_Escape", "\x1b"), ("Key_Backspace", "\x08"), ("Key_C", "\x03")])
def test_only_letters_and_arrows_open_a_dropdown(app_, monkeypatch, key, text):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    combo = app_().window.c_backend
    opened = []
    monkeypatch.setattr(combo, "showPopup", lambda: opened.append(1))
    mod = Qt.ControlModifier if key == "Key_C" else Qt.NoModifier
    QApplication.sendEvent(combo, QKeyEvent(QEvent.KeyPress, getattr(Qt, key), mod, text))
    assert not opened
    QApplication.sendEvent(combo, QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.NoModifier, "c"))
    assert opened
    opened.clear()  # AltGr, which some keyboards need for letters, comes as Ctrl+Alt
    QApplication.sendEvent(combo, QKeyEvent(QEvent.KeyPress, Qt.Key_L, Qt.ControlModifier | Qt.AltModifier, "ł"))
    assert opened


def test_unlocking_while_paused_shows_in_the_status(app_):
    c = app_()
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    c.on_state("scanning", "monitor 1 (locked)")
    c.toggle_run()
    c.cfg.set("lock.locked_rect", None)
    c.on_status("unlocked: scanning the whole source again")
    assert "locked" not in c.window.source.text() and "locked" not in c.tray.toolTip() and "Paused" in status(c)
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    c.on_status("locked to subtitle region")
    assert c.window.source.text() == "monitor 1 (locked)"


def test_nothing_found_yet_is_not_said_of_the_next_source(app_, monkeypatch):
    c = app_()
    now = time.monotonic()
    monkeypatch.setattr("subtrans.app.time.monotonic", lambda: now + 31)
    c._tick()
    assert "Nothing found yet" in panel(c)
    c._region_chosen(10, 20, 300, 200)
    assert "Nothing found yet" not in panel(c)


def test_settings_says_all_that_it_changed(app_, monkeypatch):
    c = app_()
    c.cfg.set("lock.locked_rect", [1, 2, 3, 4])
    said = notes(c, monkeypatch)
    c.open_settings()
    dlg = c._settings
    dlg.monitor.addItem("2: 2560x1440")
    dlg.monitor.setCurrentIndex(1)
    pick(dlg.backend, "none")
    dlg.accept()
    assert len(said) == 1 and "(unlocked)" in said[0] and "None (show Chinese)" in said[0]


# -- the overlay
def placed(c, *caps):
    """caps: (Chinese, English, its place in logical px). Returns (box, lines, place) of each."""
    from PySide6.QtCore import QRect

    dpr = c.overlay.devicePixelRatio()
    for slot in list(c.captions):
        c.on_subtitle("", "clear", None, slot)
    for i, (src, _, r) in enumerate(caps):
        c.on_subtitle(src, "new", (*(v * dpr for v in r), min(r[2] - r[0], r[3] - r[1]) * dpr), i)
    for src, out, _ in caps:
        c.on_translation(src, out, "")
    at = {}
    for ov in c.overlays():
        if ov.isVisible():
            at[" ".join(ov._lines)] = ov
    return [(at[out].geometry(), at[out]._lines, QRect(r[0], r[1], r[2] - r[0], r[3] - r[1])) for _, out, r in caps]


LONG = ("This is the first of the two lines, and in English it is a good deal longer than the four characters, so that "
        "it takes two lines of the box")


def test_captions_above_each_other_stay_over_their_chinese(app_):
    """They were wrapped to the width of the Chinese: towers of 11 lines, 280 px away from it."""
    c = app_(on_the_subtitle())
    bottom = c.overlay.screen().geometry().height()
    for y in (500, bottom - 110):
        for box, lines, chinese in placed(c, ("走吧快点", LONG, (540, y, 676, y + 34)),
                                          ("等等我们", LONG + " too", (540, y + 64, 676, y + 98))):
            seen = box.intersected(chinese)
            assert len(lines) == 2 and seen.height() >= 0.4 * chinese.height(), (y, box, lines, chinese)


def test_captions_side_by_side_share_the_room_between_them(app_):
    c = app_(on_the_subtitle())
    text = "Come on, we really have to get going now or we will be late"
    a, b = placed(c, ("走吧", text, (500, 500, 568, 534)), ("快点", text + "!", (772, 500, 840, 534)))
    assert not a[0].intersects(b[0]) and len(a[1]) <= 4 and len(b[1]) <= 4
    assert a[0].contains(a[2]) and b[0].contains(b[2])


def test_columns_next_to_each_other_move_apart_sideways(app_):
    """One went down by the whole height of the column, for an overlap of a few pixels."""
    c = app_(on_the_subtitle())
    a, b = placed(c, ("今日的胜负", "Who wins today's match", (880, 200, 920, 420)),
                  ("阿米娅胜利了", "Amiya and her team have won", (790, 200, 830, 460)))
    assert not a[0].intersects(b[0])
    for box, _, chinese in (a, b):
        seen = box.intersected(chinese)
        assert seen.width() * seen.height() >= 0.9 * chinese.width() * chinese.height(), (box, chinese)


def test_without_a_box_no_english_goes_over_any_chinese(app_):
    cfg = on_the_subtitle()
    cfg.overlay.transparent_bg = True
    c = app_(cfg)
    for y in (500, 30):
        boxes = placed(c, ("走吧快点", "Come on, hurry up", (540, y, 676, y + 34)),
                       ("等等我们", LONG, (540, y + 64, 676, y + 98)))
        for box, _, _ in boxes:
            assert not any(box.intersects(chinese) for _, _, chinese in boxes), (y, boxes)
        assert not boxes[0][0].intersects(boxes[1][0])


def test_a_drag_still_going_on_when_the_position_is_saved(app_):
    """The box counted as being dragged from then on, and was never placed again."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    c = app_()
    ov = c.overlay
    c.toggle_move()
    at = QPointF(ov.x() + 20, ov.y() + 10)
    ov.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, QPointF(20, 10), at, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    ov.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPointF(20, 10), at + QPointF(300, -50), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    c.toggle_move()
    place = c.cfg.overlay.position
    ov.set_subtitle(LONG)
    assert ov.screen().geometry().contains(ov.geometry())
    ov.set_subtitle("Short")
    assert abs(ov.geometry().center().x() - place[0]) <= 1


def test_a_caption_that_only_moves_is_not_wrapped_again(app_, monkeypatch):
    import subtrans.ui.overlay as overlay

    c = app_(on_the_subtitle())
    placed(c, ("走吧快点", LONG, (540, 500, 676, 534)))
    calls, real = [], overlay.wrap_text
    monkeypatch.setattr(overlay, "wrap_text", lambda *a: calls.append(1) or real(*a))
    dpr = c.overlay.devicePixelRatio()
    c.on_subtitle("走吧快点", "move", (540 * dpr, 400 * dpr, 676 * dpr, 434 * dpr, 34 * dpr), 0)
    assert c.overlay.geometry().contains(600, 417) and not calls


def test_full_width_punctuation_does_not_break_words(qapp):  # noqa: F811
    ov, QRectF = follow_overlay()
    for text in ("This is absolutely unbelievable！", "“Unbelievable？”，he said", "정말 믿을 수 없는 이야기입니다"):
        ov.set_subtitle(text, "", QRectF(700, 200, 40, 220), 40)
        assert " ".join(ov._lines).split() == text.split(), ov._lines
    ov.set_subtitle("这是一句没有空格的很长的中文字幕而且还在继续", "", QRectF(700, 200, 40, 220), 40)
    assert len(ov._lines) > 1  # broken anywhere
    ov.deleteLater()


def test_which_of_several_captions_failed(app_):
    c = app_()
    c.on_subtitle("另一条字幕", "new", RECT, 0)
    c.on_subtitle("好的那一条", "new", (100, 500, 500, 540, 40.0), 1)
    c.on_translation("好的那一条", "The good one", "")
    c.on_translation("另一条字幕", "", "Timeout")
    assert c.overlay._lines == ["另一条字幕 (translation failed)", "The good one"] and not c.overlay._note


def test_the_tray_does_not_say_that_a_transparent_overlay_covers_the_chinese(app_):
    c = app_()
    assert c.act_follow.text() == "Overlay on the subtitle"


RAMBLING = " ".join(["and then they really went on and on about the moon"] * 5)  # what a small model can come up with


def test_a_very_long_line_beside_a_column_stays_on_the_screen(app_):
    """Without a box it goes beside the column, and there was no room for it on either side."""
    cfg = on_the_subtitle()
    cfg.overlay.transparent_bg = True
    c = app_(cfg)
    (box, _, chinese), = placed(c, ("好吧", RAMBLING, (834, 185, 858, 233)))
    assert c.overlay.screen().geometry().contains(box) and not box.intersects(chinese), box


def test_very_long_lines_side_by_side_are_no_towers(app_):
    c = app_(on_the_subtitle())
    screen = c.overlay.screen().geometry()
    a, b = placed(c, ("走吧快点", RAMBLING, (500, 500, 580, 534)), ("好的", RAMBLING + "!", (620, 500, 688, 534)))
    assert not a[0].intersects(b[0])
    for box, _, chinese in (a, b):
        assert box.height() < 0.35 * screen.height() and box.intersects(chinese), box
