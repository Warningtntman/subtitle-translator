"""Regressions for the 1.10.0 review: text reuse, moved windows, settings, quitting, local model,
overlay. No network, and nothing here writes the real state.json."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from subtrans import win32
from subtrans.config import ClaudeCfg, LocalCfg, OverlayCfg, TranslateCfg, load_config
from subtrans.engine import CaptionSlots, FrameResult, LockSampler
from subtrans.ocr import TextBox, crop_look, same_look
from subtrans.pipeline import Pipeline
from subtrans.scoring import SubtitlePick
from subtrans.tracker import Tracker
from subtrans.translate import TranslationCache, TranslationError, TranslationService, create_translator
from subtrans.translate.base import Translator
from subtrans.translate.local import LocalLLMTranslator


def box(x0, y0, x1, y1, text=None, score=0.98) -> TextBox:
    poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return TextBox(poly=poly, text=text, rec_score=score if text else 0.0)


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# ------------------------------------------------------------------ OCR: reuse, preprocessing
def test_text_is_reused_when_its_box_is_found_a_few_pixels_off():
    """Unchanged text was read again all the time, up to 8 boxes a scan. Detection finds it a few pixels
    off from scan to scan, so the new box's pixels hashed differently. And the 64-bit hash went through
    a float, which keeps 53 bits, so mostly it didn't even match for a box in exactly the same place."""
    from PIL import Image, ImageDraw, ImageFont

    from subtrans.samples import FONT_REG

    def page(text):
        im = Image.new("RGB", (600, 120), (245, 245, 245))
        ImageDraw.Draw(im).text((60, 40), text, font=ImageFont.truetype(str(FONT_REG), 30), fill=(20, 20, 30))
        return np.asarray(im)[:, :, ::-1].copy()

    def look(first, then, box_then):
        tr = Tracker()
        b = box(57, 40, 360, 80, first)
        tr.associate([b], page(first), 0.0)
        tr.update([b], 0.0)
        again = box(*box_then)
        tr.associate([again], page(then), 0.5)
        return again.text

    line = "明日方舟新干员介绍视频"
    for wobble in ((57, 40, 360, 80), (54, 36, 364, 85), (59, 43, 357, 78), (52, 38, 358, 81)):
        assert look(line, line, wobble) == line
    assert look(line, "下一集预告已经放出十七", (54, 36, 364, 85)) is None  # another line there
    assert look("明日方舟新干员介绍视频", "明日方舟新干员介绍视频合集", (54, 36, 424, 85)) is None  # it grew


@pytest.mark.parametrize("vertical", [False, True])
def test_a_line_that_changed_anywhere_does_not_look_the_same(vertical):
    """The hash covered only the top half of a box: a vertical caption whose second half changed kept
    its old text. And it had 4 bits or so for each character of a line, too few to notice one changing."""
    from PIL import Image, ImageDraw, ImageFont

    from subtrans.samples import FONT_BOLD

    font = ImageFont.truetype(str(FONT_BOLD), 48)

    def look(text, noise=0):
        n = len(text)
        im = Image.new("RGB", (72, 52 * n + 20) if vertical else (50 * n + 20, 72), (90, 110, 130))
        d = ImageDraw.Draw(im)
        for i, ch in enumerate(text):
            d.text((10, 6 + 52 * i) if vertical else (10 + 50 * i, 2), ch, font=font, fill="white",
                   stroke_width=3, stroke_fill="black")
        a = np.asarray(im)[:, :, ::-1].astype(np.int16)
        a = np.clip(a + np.random.default_rng(1).integers(-noise, noise + 1, a.shape), 0, 255).astype(np.uint8)
        return crop_look(a, box(0, 0, a.shape[1], a.shape[0]).poly)

    for a, b in (("我们一定能赢", "我们一定会输"), ("阿米娅的胜利", "阿米娅的失败"), ("这是最后一次机会", "这是最后二次机会"),
                 ("我们土地很大", "我们士地很大"), ("这是周末吗", "这是周未吗")):
        assert not same_look(look(a), look(b)), (a, b)
        assert same_look(look(a), look(a, noise=6))


@pytest.mark.parametrize("shape", [(1504, 2256, 3), (700, 500, 3), (97, 333, 3)])
def test_faster_detection_input_is_bit_for_bit_the_same(shape):
    from rapidocr.ch_ppocr_det.utils import DetPreProcess

    from subtrans.ocr import _fast_det_input

    img = np.random.default_rng(1).integers(0, 256, shape, np.uint8)
    for mean, std in ((None, None), ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])):
        pre = DetPreProcess(1280, "max", mean, std)
        want = DetPreProcess._subtrans_original(pre, img) if hasattr(DetPreProcess, "_subtrans_original") else pre(img)
        got = _fast_det_input(pre, img)
        assert got.dtype == want.dtype == np.float32 and got.flags["C_CONTIGUOUS"]
        assert np.array_equal(got, want)


# ------------------------------------------------------------------ the captured window moves
def result(t, rect, text="我们明天早上见面吧") -> FrameResult:
    pick = SubtitlePick(text=text, lines=[text], rect=rect, score=8.0, indices=[0], line_height=50.0)
    return FrameResult(t=t, frame_w=1280, frame_h=720, ocr_ran=True, pick=pick, picks=[pick])


def test_the_translation_follows_a_line_that_moves():
    """With the overlay on the subtitle, the English stayed where the line first appeared when the
    window was dragged, or the line moved, until the next line."""
    cfg = load_config(use_state=False)
    calls = []
    pipe = Pipeline(cfg, lambda *a: calls.append(a))
    state, sampler, engine = CaptionSlots(cfg.subtitle), LockSampler(cfg.lock), MagicMock()

    def scan(t, rect, src):
        pipe._emit(result(t, rect), src, state, sampler, engine, src, t, False)

    here, there = (0, 0, 1280, 720), (400, 100, 1280, 720)
    scan(0.0, (300, 600, 900, 650), here)
    scan(0.4, (303, 601, 898, 652), here)  # detection wobble: stays put
    assert [c[1] for c in calls] == ["new"]
    scan(0.8, (300, 600, 900, 650), there)  # the window was dragged
    assert calls[-1] == ("我们明天早上见面吧", "move", (700, 700, 1300, 750, 50.0), 0)
    scan(1.2, (300, 600, 900, 650), there)
    assert len(calls) == 2  # said once
    scan(1.6, (300, 100, 900, 150), there)  # the same line, now at the top
    assert calls[-1][1:3] == ("move", (700, 200, 1300, 250, 50.0)) and len(calls) == 3


def test_lock_ignores_where_subtitles_were_before_the_window_moved(monkeypatch):
    """Sightings are screen coordinates: after the window moved, Lock covered both places."""
    import subtrans.pipeline as pl

    class MovingCapturer:
        def __init__(self, method="mss"):
            self.method, self.notice, self.n = method, "", 0

        def capture_rect(self, cfg, lock, locked):
            self.n += 1
            src = (0, 0, 640, 360) if self.n <= 3 else (300, 50, 640, 360)
            return src, src, "window 'x'", False

        def grab(self, rect):
            return np.zeros((360, 640, 3), np.uint8)

        def close(self):
            pass

    samplers = []
    real = pl.LockSampler
    monkeypatch.setattr(pl, "LockSampler", lambda cfg: samplers.append(real(cfg)) or samplers[-1])
    monkeypatch.setattr(pl, "Capturer", MovingCapturer)
    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: MagicMock())

    class Engine:
        def __init__(self, cfg, ocr):
            self.diff = MagicMock()

        def reset(self):
            pass

        def process(self, frame, t, debug=False, locked=False, force=False):
            return result(t, (100, 300, 500, 340))

    monkeypatch.setattr(pl, "SubtitleEngine", Engine)
    cfg = load_config(use_state=False)
    cfg.capture.interval_s = 0.01
    pipe = Pipeline(cfg, lambda *a: None)
    pipe.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not (samplers and len(samplers[0].rects) >= 3
                                               and samplers[0].rects[-1][0] == 400):
        time.sleep(0.01)
    pipe.stop()
    assert set(samplers[0].rects) == {(400, 350, 800, 390)}


# ------------------------------------------------------------------ settings
def test_no_state_leaves_state_json_alone(tmp_path):
    """--no-state started from empty overrides and then saved them over the user's own."""
    state = tmp_path / "state.json"
    text = json.dumps({"overlay": {"position": [5, 6]}, "translate": {"backend": "local"}})
    state.write_text(text, encoding="utf-8")
    cfg = load_config(state_path=state, use_state=False)
    cfg.set("window.position", [1, 2])
    cfg.save_state()
    assert state.read_text(encoding="utf-8") == text


def test_our_own_windows_are_not_offered_for_capture(monkeypatch):
    """The picker left out a window called "Subtitle Translator", but the title has the version in it."""
    import ctypes
    import os

    if not win32.IS_WINDOWS:
        pytest.skip("Windows only")
    me = os.getpid()
    owner = {1: me, 2: me + 4}

    def enum(cb, _):
        for hwnd in owner:
            cb(hwnd, 0)

    def pid_of(hwnd, out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_ulong))[0] = owner[hwnd]
        return 1

    fake = SimpleNamespace(EnumWindows=enum, IsWindowVisible=lambda h: 1, IsIconic=lambda h: 0,
                           GetWindowLongPtrW=lambda h, i: 0, GetWindowThreadProcessId=pid_of)
    monkeypatch.setattr(win32, "user32", fake)
    monkeypatch.setattr(win32, "_cloaked", lambda h: False)
    monkeypatch.setattr(win32, "_title", lambda h: {1: "Subtitle Translator 1.9.0", 2: "bilibili"}[h])
    assert win32.list_windows() == [(2, "bilibili")]


# ------------------------------------------------------------------ translators
def test_closing_the_local_model_interrupts_its_start_up(monkeypatch):
    """close() waited for the start-up to finish (up to start_timeout_s), and Quit with it."""
    import subtrans.translate.local as local

    proc = MagicMock(stdout=iter(()))
    proc.poll.return_value = None
    monkeypatch.setattr(local.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(local, "_JOB", MagicMock())

    class NotYet:
        def get(self, *a, **k):
            time.sleep(0.02)
            raise OSError("not listening yet")

    monkeypatch.setattr(local, "http_session", lambda local=False: NotYet())
    tr = LocalLLMTranslator(LocalCfg(start_timeout_s=8))
    monkeypatch.setattr(tr, "available", lambda: (True, ""))
    errors = []

    def start():
        try:
            tr._ensure_server()
        except TranslationError as e:
            errors.append(str(e))

    th = threading.Thread(target=start)
    th.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    tr.close()
    assert time.monotonic() - t0 < 2
    th.join(2)
    assert errors and "closed" in errors[0] and proc.terminate.called


def test_quotes_are_only_stripped_when_they_wrap_the_whole_line():
    c = LocalLLMTranslator.clean
    assert c('"Yes" and "no"') == '"Yes" and "no"'
    assert c('"Hello," he said, "goodbye."') == '"Hello," he said, "goodbye."'
    assert c("“Go” or “stay”") == "“Go” or “stay”"
    assert c("'Tis the season") == "'Tis the season" and c("The boys'") == "The boys'"  # apostrophes
    assert c('"It\'s fine."') == "It's fine." and c("“Hello there.”") == "Hello there."
    assert c('"He called it "brotherhood.""') == 'He called it "brotherhood."'
    assert c("'I'm goin' home'") == "I'm goin' home" and c("'Yes' and 'no'") == "'Yes' and 'no'"
    # Japanese and Chinese put no spaces around them
    for line in ("「はい」と「いいえ」", "「好」和「不好」", "“是”與“否”"):
        assert c(line) == line
    assert c("「好的」") == "好的" and c("「他說「好」」") == "他說「好」"


def test_a_line_that_is_the_same_in_traditional_chinese_is_a_translation(monkeypatch):
    """你好 is 你好 in Traditional Chinese too: it was reported as "no translation"."""
    tr = LocalLLMTranslator(LocalCfg(), target="zh-TW")
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "你好")
    assert tr.translate("你好", []) == "你好"
    replies = iter(["听我的", "聽我的"])  # an echo (every character of it is in Big5): asked again
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: next(replies))
    assert tr.translate("听我的", []) == "聽我的"
    replies = iter(["这个计划", "這個計劃"])  # an echo that differs in Traditional: asked again
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: next(replies))
    assert tr.translate("这个计划", []) == "這個計劃"


def test_google_refusing_several_lines_at_once_counts_as_one_refusal(monkeypatch):
    """Up to 3 lines are asked at once: each refusal doubled the pause, 40 minutes instead of 10."""
    from subtrans.translate import backends

    barrier = threading.Barrier(3)

    class Session:
        def get(self, *a, **k):
            barrier.wait(5)
            return SimpleNamespace(status_code=302)

    monkeypatch.setattr(backends, "http_session", lambda: Session())
    g = backends.GoogleTranslator()
    threads = [threading.Thread(target=g._google, args=("你好",)) for _ in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert g._blocked_until - time.monotonic() <= g.COOLDOWN_S
    assert g._cooldown == 2 * g.COOLDOWN_S  # refused again after the pause: a longer one


def test_an_answer_from_the_last_model_is_not_cached_as_the_new_ones():
    """Translators shared the live settings, so a reply that came after switching model was cached
    under the new model's name."""
    cfg = TranslateCfg(backend="claude", claude=ClaudeCfg(model="claude-opus-5-5"))
    old = create_translator(cfg)
    cfg.claude.model = "claude-haiku-5-5"  # picked in the control window while a line is translating
    assert "claude-opus-5-5" in old.cache_tag and "claude-haiku-5-5" in create_translator(cfg).cache_tag


class Slow(Translator):
    name = "slow"

    def __init__(self):
        self.calls = 0

    def translate(self, text, context):
        self.calls += 1
        time.sleep(0.05)
        return "Hello"


def test_a_line_whose_early_translation_just_finished_is_not_translated_twice(monkeypatch):
    tr, results = Slow(), []
    svc = TranslationService(tr, TranslationCache(None), lambda *a: results.append(a))
    svc.prefetch("你好")
    real, waited = svc._cached, []

    def cached(t, text):
        hit = real(t, text)
        if not waited:  # the early translation finishes right after submit() looked for it
            waited.append(1)
            deadline = time.monotonic() + 3
            while svc._inflight and time.monotonic() < deadline:
                time.sleep(0.01)
        return hit

    monkeypatch.setattr(svc, "_cached", cached)
    svc.submit("你好")
    time.sleep(0.2)
    svc.close()
    assert tr.calls == 1 and [r[:2] for r in results] == [("你好", "Hello")]


# ------------------------------------------------------------------ overlay and windows
def test_move_mode_shows_the_overlay_even_when_it_is_switched_off(qapp):
    from subtrans.ui.overlay import SubtitleOverlay

    ov = SubtitleOverlay(OverlayCfg())
    ov.set_user_hidden(True)
    ov.set_move_mode(True)  # was an empty 640x480 box
    assert ov.isVisible() and "drag to move" in " ".join(ov._lines) and ov.height() < 200
    ov.set_move_mode(False)
    assert not ov.isVisible()
    ov.deleteLater()


def test_saving_the_overlay_position_does_not_nudge_it(qapp):
    from subtrans.ui.overlay import SubtitleOverlay

    ov = SubtitleOverlay(OverlayCfg())
    saved = []

    def save(x, y):
        saved.append((x, y))
        ov.cfg.position = [x, y]

    ov.position_changed.connect(save)
    for _ in range(4):
        ov.set_move_mode(True)
        ov.set_move_mode(False)
    assert len(set(saved)) == 1  # crept up and left by 1 px each time
    ov.deleteLater()


def test_a_long_run_of_chinese_wraps_even_with_a_space_in_the_line(qapp):
    from PySide6.QtGui import QFont, QFontMetricsF

    from subtrans.ui.overlay import wrap_text

    f = QFont("Microsoft YaHei")
    f.setPixelSize(40)
    fm = QFontMetricsF(f)
    lines = wrap_text("因为博士你今天想偷懒所以她才会离开我们 对吧", fm, 300)
    assert all(fm.horizontalAdvance(ln) <= 300 for ln in lines)
    assert "".join(lines).replace(" ", "") == "因为博士你今天想偷懒所以她才会离开我们对吧"
    assert wrap_text("Good morning, everyone", fm, 100000) == ["Good morning, everyone"]


def test_a_box_at_the_edge_of_a_second_monitor_keeps_its_size(monkeypatch):
    """x1 / y1 are just outside the box; at a monitor's edge they were looked up on another one."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QGuiApplication

    from subtrans.ui import geometry

    def screen(x, y, w, h, dpr):
        return SimpleNamespace(geometry=lambda: QRect(x, y, w, h), devicePixelRatio=lambda: dpr)

    first, second = screen(0, 0, 1504, 1003, 1.5), screen(2256, 0, 1920, 1080, 1.0)
    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: [first, second]))
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: first))
    r = geometry.phys_rect_to_logical(2256, 0, 2256 + 1920, 1080)
    assert (r.x(), r.y(), r.width(), r.height()) == (2256, 0, 1920, 1080)
    r = geometry.phys_rect_to_logical(0, 0, 2256, 1504)  # next to the second monitor
    assert (r.width(), round(r.height())) == (1504, 1003)


@pytest.fixture
def window(qapp):
    from subtrans.ui.control_window import ControlWindow

    ctl = MagicMock()
    ctl.pipeline.paused = ctl.pipeline.debug = ctl.pipeline.locked = False
    ctl.overlay.user_hidden = ctl.overlay.move_mode = False
    w = ControlWindow(ctl, load_config(use_state=False), [(1, "1 (1920x1080)")])
    yield w
    w._quitting = True
    w.deleteLater()


def test_text_from_the_screen_is_never_read_as_html(window):
    from PySide6.QtCore import Qt

    window.set_status("ok", "Running <b>x</b> & more")
    assert "Running &lt;b&gt;x&lt;/b&gt; &amp; more" in window.status.text()
    window.show_captions([("<b>一</b>", "<i>one</i>", "")])
    for label in (window.source, window.problem, window.message, window.rows[0].src, window.rows[0].dst):
        assert label.textFormat() == Qt.PlainText


def test_minimising_the_window_is_not_hiding_it_to_the_tray(window, monkeypatch):
    from PySide6.QtGui import QHideEvent

    ev = QHideEvent()
    monkeypatch.setattr(ev, "spontaneous", lambda: True, raising=False)
    window.hideEvent(ev)
    window.ctl.notify.assert_not_called()
    window.hideEvent(QHideEvent())
    window.ctl.notify.assert_called_once()


# ------------------------------------------------------------------ the scanning thread
def fake_window_capture(monkeypatch, wins, alive=lambda h: True):
    monkeypatch.setattr(win32, "list_windows", lambda: list(wins))
    monkeypatch.setattr(win32, "is_window", alive)
    monkeypatch.setattr(win32, "window_rect", lambda h: (0, 0, 640, 360))


def run_pipeline(monkeypatch, cfg, grab, seconds=20.0, until=lambda statuses: False):
    """Pipeline._run with the real Capturer, ``grab`` instead of real grabs and an engine that finds
    nothing. Returns the status messages."""
    import subtrans.pipeline as pl
    from subtrans.capture import Capturer

    monkeypatch.setattr(Capturer, "grab", grab)
    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: MagicMock())
    engine = MagicMock()
    engine.process.side_effect = lambda frame, t, **k: FrameResult(t=t, frame_w=640, frame_h=360, ocr_ran=False)
    monkeypatch.setattr(pl, "SubtitleEngine", lambda cfg, ocr: engine)
    statuses = []
    cfg.capture.interval_s = 0.02
    pipe = Pipeline(cfg, lambda *a: None, on_status=statuses.append)
    pipe.start()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not until(statuses):
        time.sleep(0.02)
    pipe.stop()
    return statuses


def test_window_capture_survives_failed_grabs_after_the_title_changed(monkeypatch):
    """After 3 failed grabs (locked PC) the grabber is replaced, and the new one looked the window up
    by the title it had when it was picked: with another Chrome window open it was never found again."""
    wins = [(11, "视频A - Google Chrome"), (22, "Mail - Google Chrome")]
    fake_window_capture(monkeypatch, wins)
    cfg = load_config(use_state=False)
    cfg.capture.source, cfg.capture.window_title = "window", "视频A - Google Chrome"
    n = []

    def grab(self, rect):
        n.append(1)
        if len(n) == 3:
            wins[0] = (11, "视频B - Google Chrome")
        if 3 < len(n) <= 7:
            raise OSError("BitBlt failed")
        return np.zeros((360, 640, 3), np.uint8)

    statuses = run_pipeline(monkeypatch, cfg, grab, until=lambda s: len(n) > 12 or any("not found" in x for x in s))
    assert len(n) > 12 and not any("not found" in s for s in statuses)


def test_the_status_keeps_saying_that_scans_fail(monkeypatch):
    """The next try, which failed too, put "monitor 1" back over "scan failed"."""
    n = []

    def grab(self, rect):
        n.append(1)
        if 2 <= len(n) <= 4:
            raise OSError("BitBlt failed")
        return np.zeros((360, 640, 3), np.uint8)

    cfg = load_config(use_state=False)
    grabs = {}  # status -> how many grabs had been made when it was last shown

    def until(statuses):
        return len(n) > 6

    real = Pipeline.__init__

    def init(self, *a, on_status, **k):
        real(self, *a, on_status=lambda s: (grabs.__setitem__(s, len(n)), on_status(s)), **k)

    monkeypatch.setattr(Pipeline, "__init__", init)
    statuses = run_pipeline(monkeypatch, cfg, grab, until=until)
    assert statuses[-3:] == ["monitor 1", "scan failed (OSError); retrying", "monitor 1"]
    assert grabs["monitor 1"] >= 5  # not before a grab worked again


def test_a_bad_ignore_pattern_is_reported(monkeypatch):
    """It ended the scanning thread before anything could be logged: "Loading OCR models..." for ever."""
    import subtrans.pipeline as pl

    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: MagicMock())
    cfg = load_config(use_state=False)
    cfg.heuristics.ignore_patterns = ["*弹幕*"]
    statuses = []
    pipe = Pipeline(cfg, lambda *a: None, on_status=statuses.append)
    pipe.start()
    pipe._thread.join(10)
    assert "ignore_patterns" in statuses[-1] and "*弹幕*" in statuses[-1]


def test_lock_after_unlock_does_not_use_the_locked_bands_coordinates(monkeypatch):
    """The last scan's video area was relative to the locked band. Locking again before the next
    scan (paused, say) took it as relative to the screen, and saved a band off the subtitle."""
    cfg = load_config(use_state=False)
    cfg.capture.source, cfg.capture.region = "region", [0, 0, 1920, 1080]
    cfg.lock.min_samples = 3
    cfg.lock.locked_rect = [702, 552, 798, 91]
    pipe = Pipeline(cfg, lambda *a: None)
    sampler, engine, cap = LockSampler(cfg.lock), MagicMock(), MagicMock()
    cap.source_rect.return_value = ((0, 0, 1920, 1080), "region")
    for _ in range(4):
        sampler.add((950, 570, 1250, 610), 40.0)
    band = FrameResult(t=0, frame_w=798, frame_h=91, ocr_ran=True, video_rect=(0, 0, 798, 91))
    pipe.last_result = band  # the last scan, of the locked band
    pipe.unlock()
    pipe.lock()
    pipe._handle_commands(engine, cap, sampler, CaptionSlots(cfg.subtitle))
    l, t, w, h = cfg.lock.locked_rect
    assert l <= 950 and l + w >= 1250 and t <= 570 and t + h >= 610


# ------------------------------------------------------------------ windows
def test_a_hidden_window_is_not_scanned(monkeypatch):
    """A player closed to the tray keeps its window and its rectangle: whatever was behind it was
    scanned and translated."""
    if not win32.IS_WINDOWS:
        pytest.skip("Windows only")
    from PySide6.QtWidgets import QApplication, QWidget

    _ = QApplication.instance() or QApplication([])
    w = QWidget()
    w.setGeometry(100, 100, 300, 200)
    w.show()
    hwnd = int(w.winId())
    visible = win32.window_rect(hwnd)
    w.hide()
    assert visible is not None and win32.window_rect(hwnd) is None
    w.deleteLater()


def test_the_window_with_exactly_the_picked_title_wins(monkeypatch):
    monkeypatch.setattr(win32, "list_windows", lambda: [(11, "Bilibili - Notepad"), (22, "Bilibili")])
    assert win32.find_window("Bilibili") == 22
    assert win32.find_window("bilibili - note") == 11  # part of a title still works


def test_the_overlay_goes_to_the_monitor_being_scanned(monkeypatch):
    """Monitors are numbered in the order Windows lists them, and the main one isn't always first."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QGuiApplication

    from subtrans.ui import geometry

    main = SimpleNamespace(geometry=lambda: QRect(0, 0, 1920, 1080))
    side = SimpleNamespace(geometry=lambda: QRect(-2560, 0, 2560, 1440))
    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: [main, side]))
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: main))
    monkeypatch.setattr(win32, "monitor_corners", lambda: [(-2560, 0), (0, 0)])
    assert geometry.screen_for_monitor(1) is side and geometry.screen_for_monitor(2) is main
    assert geometry.screen_for_monitor(3) is side  # unplugged: Capturer.monitor_rect takes the first one too
    monkeypatch.setattr(win32, "monitor_corners", lambda: [])  # not known: the main one is 1
    assert geometry.screen_for_monitor(1) is main and geometry.screen_for_monitor(2) is side


def test_monitor_corners_are_in_the_capture_order():
    import mss

    if not win32.IS_WINDOWS:
        pytest.skip("Windows only")
    with mss.MSS() as s:
        assert win32.monitor_corners() == [(m["left"], m["top"]) for m in s.monitors[1:]]


def test_a_hidden_window_gives_way_to_a_new_one_with_the_same_title(monkeypatch):
    """A player closed to the tray and opened again in a new window: the old window still exists."""
    from subtrans.capture import Capturer

    wins, hidden = [(11, "哔哩哔哩 - Player")], set()
    fake_window_capture(monkeypatch, wins)
    monkeypatch.setattr(win32, "window_rect", lambda h: None if h in hidden else (h, 0, 640, 360))
    cfg = load_config(use_state=False).capture
    cfg.source, cfg.window_title = "window", "哔哩哔哩 - Player"
    cap = Capturer("mss")
    assert cap.source_rect(cfg)[0][0] == 11
    hidden.add(11)
    wins[:] = [(22, "Something else - Player")]  # the same program, but not that window
    assert cap.source_rect(cfg) == (None, "window '哔哩哔哩 - Player' is hidden or minimised")
    wins.append((33, "哔哩哔哩 - Player"))
    assert cap.source_rect(cfg)[0][0] == 33
    cap.close()


# ------------------------------------------------------------------ translation service
def test_clearing_a_cache_file_in_use_is_tried_again(tmp_path, monkeypatch):
    import subtrans.translate.base as base

    path = tmp_path / "cache.json"
    cache = TranslationCache(path)
    cache.put("google:en", "你好", "Hello")
    cache.save()
    real = base.write_atomic

    def in_use(*a):
        raise PermissionError("in use")

    monkeypatch.setattr(base, "write_atomic", in_use)
    assert cache.clear() == 1
    monkeypatch.setattr(base, "write_atomic", real)
    cache.save()
    assert len(TranslationCache(path)) == 0  # the old lines came back after a restart


def test_a_line_sent_to_a_new_translator_is_not_its_own_context():
    class Failing(Translator):
        name = "failing"

        def translate(self, text, context):
            raise TranslationError("no key")

    seen = []

    class Next(Translator):
        name = "next"

        def translate(self, text, context):
            seen.append((text, list(context)))
            return "Where are you?"

    failed = threading.Event()
    svc = TranslationService(Failing(), TranslationCache(None),
                             lambda text, out, err, gen: failed.set() if text == "你在哪里" else None)
    svc.submit("早上好")
    svc.submit("你在哪里")
    assert failed.wait(5)
    svc.set_translator(Next())
    deadline = time.monotonic() + 5
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    svc.close()
    assert seen == [("你在哪里", ["早上好"])]


def test_two_captions_sent_to_a_new_translator_keep_their_own_context():
    """With two on screen, each got itself as context, and the first one the one after it as well."""
    class Failing(Translator):
        name = "failing"

        def translate(self, text, context):
            raise TranslationError("no key")

    seen, failed = {}, []

    class Next(Translator):
        name = "next"

        def translate(self, text, context):
            seen[text] = list(context)
            return "English"

    svc = TranslationService(Failing(), TranslationCache(None), lambda text, out, err, gen: failed.append(text))
    svc.submit("早上好")
    svc.submit("上面的字幕", 0)
    svc.submit("下面的字幕", 1)
    deadline = time.monotonic() + 5
    while len(failed) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    svc.set_translator(Next())
    while len(seen) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == {"上面的字幕": ["早上好"], "下面的字幕": ["早上好", "上面的字幕"]}
    assert list(svc.context) == ["早上好", "上面的字幕", "下面的字幕"]
    svc.close()


# ------------------------------------------------------------------ settings dialog
def test_ok_in_settings_changes_only_what_was_changed(qapp):
    from subtrans.ui.settings_dialog import SettingsDialog

    cfg = load_config(use_state=False)
    cfg.overlay.opacity, cfg.overlay.cover_opacity = 0.58, 0.29  # int(0.58 * 100) is 57
    cfg.capture.interval_s, cfg.overlay.font_size = 5.0, 120  # more than the dialog's fields go to
    before = json.dumps(cfg._state)
    dlg = SettingsDialog(cfg, ["1: 1920x1080"])
    assert dlg.apply() == {"capture": False, "translator": False, "overlay": False}
    assert json.dumps(cfg._state) == before
    assert (cfg.overlay.opacity, cfg.overlay.cover_opacity) == (0.58, 0.29)
    assert (cfg.capture.interval_s, cfg.overlay.font_size) == (5.0, 120)
    dlg.font_size.setValue(40)
    assert dlg.apply()["overlay"] and cfg.overlay.font_size == 40
    dlg.deleteLater()


# ------------------------------------------------------------------ the app itself
@pytest.fixture
def controller(qapp, tmp_path):
    from app_harness import close_controller, make_controller

    made = []

    def make(cfg=None, **kw):
        made.append(make_controller(cfg or load_config(use_state=False), tmp_path, **kw))
        return made[-1]

    yield make
    for c in made:
        close_controller(c)


def test_a_moved_line_takes_its_translation_along(controller):
    from subtrans.translate import NoopTranslator

    cfg = load_config(use_state=False)
    cfg.overlay.position_mode, cfg.overlay.hide_from_capture = "subtitle", True
    c = controller(cfg, translator=NoopTranslator(), in_tray=True)
    c.on_subtitle("你在哪里", "new", (100, 300, 500, 340, 40.0), 0)
    c.on_translation("你在哪里", "Where are you?", "")
    before = c.overlay.geometry()
    c.on_subtitle("你在哪里", "move", (100, 420, 500, 460, 40.0), 0)
    after = c.overlay.geometry()
    assert after.y() > before.y() and c.overlay._text == "Where are you?"
    c.on_subtitle("旧的一行", "move", (0, 0, 10, 10, 5.0), 7)  # cleared meanwhile: nothing to move
    assert 7 not in c.captions


def test_start_up_warnings_are_shown(controller, monkeypatch):
    """The translator is made before the window and the tray icon: its warnings only reached the log."""
    monkeypatch.delenv("DEEPL_AUTH_KEY", raising=False)
    cfg = load_config(use_state=False)
    cfg.translate.backend, cfg.window.show_on_start = "deepl", True
    c = controller(cfg)
    assert "DEEPL_AUTH_KEY not set" in c.window.problem.text()


def test_quitting_lets_a_new_start_in_only_once_everything_is_saved(controller, monkeypatch):
    """A start during the last seconds of the old process found it "already running" and did nothing.
    Let in too early, it would read the settings and translations before they were saved."""
    order = []
    from subtrans.translate import NoopTranslator

    ctl = controller(translator=NoopTranslator(), in_tray=True)
    ns = type(ctl).quit.__globals__
    ns["instance_server"] = SimpleNamespace(close=lambda: order.append("let in"))
    ns["app"] = SimpleNamespace(quit=lambda: order.append("quit"))
    ctl.cfg.save_state = lambda: order.append("settings")
    ctl.pipeline.stop = lambda: order.append("scanning")
    close = ctl.service.close
    monkeypatch.setattr(ctl.service, "close", lambda: (close(), order.append("translations")))
    ctl.quit()
    assert order == ["settings", "scanning", "translations", "let in", "quit"]


def test_picking_a_monitor_moves_the_overlay_there(controller):
    from subtrans.translate import NoopTranslator

    c = controller(translator=NoopTranslator(), in_tray=True)
    c.set_source_screen(2)
    assert [ov.monitor for ov in c.overlays()] == [2]


def test_a_new_monitor_shows_up_in_the_control_window(controller, monkeypatch):
    import mss

    from subtrans.translate import NoopTranslator

    c = controller(translator=NoopTranslator(), in_tray=True)

    class Two:
        monitors = [dict(left=0, top=0, width=4480, height=1440), dict(left=0, top=0, width=1920, height=1080),
                    dict(left=1920, top=0, width=2560, height=1440)]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(mss, "MSS", Two)
    c.set_source_screen(2)
    assert "2 (2560x1440)" in c.window.c_source.currentText()


def test_a_box_that_capture_can_see_is_blacked_out_at_once(controller):
    """Only every half second: until then the app could read its own translation off the screen."""
    from subtrans.translate import NoopTranslator

    cfg = load_config(use_state=False)
    cfg.overlay.hide_from_capture = False
    c = controller(cfg, translator=NoopTranslator(), in_tray=True)
    c.on_subtitle("你在哪里", "new", (100, 300, 500, 340, 40.0), 0)
    assert c.pipeline._masks() == []
    c.on_translation("你在哪里", "君はどこにいるの", "")
    assert len(c.pipeline._masks()) == 1
    # taken down: a frame grabbed just before still shows it
    c.on_subtitle("", "clear", None, 0)
    assert len(c.pipeline._masks()) == 1
    time.sleep(c.pipeline.MASK_LINGER_S + 0.05)
    assert c.pipeline._masks() == []


def test_a_box_that_goes_while_a_frame_is_grabbed_is_blacked_out_of_it():
    pipe = Pipeline(load_config(use_state=False), lambda *a: None)
    pipe.MASK_LINGER_S = 0.0
    pipe.set_mask_rects([(10, 10, 20, 20)])
    before = pipe._masks()
    pipe.set_mask_rects([(50, 50, 20, 20)])
    frame = np.full((100, 100, 3), 255, np.uint8)
    pipe._apply_mask(frame, (0, 0, 100, 100), before)
    assert not frame[10:30, 10:30].any() and not frame[50:70, 50:70].any() and frame[80, 80, 0] == 255


def test_the_window_names_the_translator_that_answered(controller, monkeypatch):
    from subtrans.translate.backends import GoogleTranslator

    tr = GoogleTranslator()
    monkeypatch.setattr(tr, "_google", lambda text: "Hello" if text == "你好" else None)
    monkeypatch.setattr(tr._fallback, "translate", lambda text, ctx: "Where are you?")
    c = controller(translator=tr, in_tray=True)
    from app_harness import pump

    for line, who in (("你好", "Google"), ("你在哪里", "MyMemory")):
        c.on_subtitle(line, "new", (100, 300, 500, 340, 40.0), 0)
        deadline = time.monotonic() + 5
        while c.captions[0]["out"] is None and time.monotonic() < deadline:
            pump()
        assert who in c.window.meta.text()


# ------------------------------------------------------------------ finding the captions
class SceneOcr:
    """Finds and reads the text boxes in ``scene``: (x0, y0, x1, y1, text[, confidence])."""

    two_stage_available = True

    def __init__(self):
        self.last_timings, self.scene, self.read = {}, [], []

    def detect(self, frame):
        self.last_timings = {"det": 0.0}
        return [box(*s[:4]) for s in self.scene]

    def recognize(self, frame, boxes):
        self.read = []
        for b in boxes:
            s = min(self.scene, key=lambda s: abs((s[0] + s[2]) / 2 - b.cx) + abs((s[1] + s[3]) / 2 - b.cy))
            b.text = s[4]
            b.rec_score = b.min_conf = s[5] if len(s) > 5 else 0.98
            self.read.append(b.text)


def scene_engine(monkeypatch, video=(100, 100, 1380, 820)):
    """An engine that sees SceneOcr's text, with the video area known. The picture under the text
    keeps moving, so nothing is reused."""
    import subtrans.engine as engine
    import subtrans.tracker as tracker
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    monkeypatch.setattr(tracker, "same_look", lambda a, b: False)
    monkeypatch.setattr(engine, "_same_pixels", lambda a, b: False)
    cfg = Config()
    cfg.ocr.video_detect = False
    eng = SubtitleEngine(cfg, SceneOcr())
    monkeypatch.setattr(eng.diff, "video_rect", lambda: video)
    frame = np.zeros((900, 1500, 3), np.uint8)

    def scan(t, *scene, force=True):
        eng.ocr.scene = list(scene)
        return [p.text for p in eng.process(frame, t=t, force=force).picks]

    return eng, scan


def test_captions_show_where_a_danmaku_passed(monkeypatch):
    """A caption that came up where a danmaku had just been took over its track, "moving" included, and
    that was never cleared: neither it nor the captions after it at that spot were shown."""
    eng, scan = scene_engine(monkeypatch)
    dan = "前方高能预警非战斗人员"
    scan(0.0, (900, 740, 1340, 780, dan))
    scan(0.5, (750, 740, 1190, 780, dan))  # it slides left
    lines = ["小猫快过来这里吧", "肉丸已经熟了哦哦", "趁热吃别烫着了呀"]
    shown = [scan(1.0 + 0.5 * i, (740, 740, 1180, 780, lines[i // 4])) for i in range(12)]
    assert [s for s in shown if s] and shown[-1] == [lines[2]] and [lines[0]] in shown and [lines[1]] in shown


@pytest.mark.parametrize("every", [0.4, 0.55, 0.7])
def test_danmaku_coming_in_from_the_right_is_not_a_caption(monkeypatch, every):
    """While a danmaku is still coming in, its box grows leftwards from the edge of the video. That
    didn't count as moving, so the part of it already in view was shown as a caption."""
    eng, scan = scene_engine(monkeypatch)
    text, ch = "这个角色真的太可爱了吧啊", 32
    speed = (1280 + ch * len(text)) / 8.0
    for phase in (0.0, 0.3, 0.6):
        for k in range(16):
            t = 20 * phase * 10 + every * (k + phase)
            x = 1380 - speed * every * (k + phase)
            seen = min(len(text), int((1380 - x) // ch))
            scene = [(x, 300, min(1380, x + ch * len(text)), 336, text[:seen])] if seen > 0 else []
            assert scan(t, *scene) == []


def test_a_caption_that_reaches_the_edge_of_the_video_is_shown(monkeypatch):
    eng, scan = scene_engine(monkeypatch)
    wide = (110, 740, 1378, 790, "这是一行特别长的字幕一直写到画面的最右边为止")
    assert [scan(0.5 * i, wide) for i in range(3)][-1] == [wide[4]]


def test_danmaku_first_read_when_nearly_in_is_not_a_caption(monkeypatch):
    """With more text on screen than is read per scan, it was seen coming in but read only at its second
    sighting. That counted as confirmed, though there was no text yet to see the movement by."""
    eng, scan = scene_engine(monkeypatch)
    dan = "方天生一道二进到种成"  # 32 px a character, moving 120 px a scan
    crowd = [(110, 110 + 70 * i, 480, 170 + 70 * i, "你说的都对呀" + "一二三四五六七八"[i]) for i in range(8)]
    shown = [scan(0.0, *crowd), scan(0.55, *crowd, (1193, 468, 1380, 500, dan[:5]))]
    assert dan[:5] not in eng.ocr.read
    for i, (x0, x1) in enumerate([(1072, 1380), (952, 1272), (832, 1152)]):
        shown.append(scan(1.1 + 0.55 * i, (x0, 468, x1, 500, dan)))
    assert not any(dan in picks for picks in shown)


def test_a_danmaku_coming_into_a_captions_row_leaves_the_caption_alone(monkeypatch):
    """The first character of it in view, 我, is in the caption as well."""
    eng, scan = scene_engine(monkeypatch)
    cap = (500, 740, 900, 780, "我不知道该怎么办")
    text, shown = "我也想去玩这个游戏啊", []
    for k in range(12):
        x = 1430 - 95 * (k - 4)  # at first only 我 is in view
        seen = min(len(text), int((1380 - x) // 40))
        scene = [cap] + ([(x, 742, min(1380, x + 400), 778, text[:seen])] if seen > 0 and x > 920 else [])
        shown.append(scan(0.5 * k, *scene))
    assert all(p == [cap[4]] for p in shown[1:])


def test_text_beside_the_video_is_not_cut_off_by_its_edge(monkeypatch):
    """A chat line in the caption's row that shares its characters."""
    eng, scan = scene_engine(monkeypatch, video=(100, 100, 1000, 606))
    cap, chat = (300, 540, 700, 576, "好的我们现在就出发吧"), (1040, 545, 1100, 571, "好的")
    shown = [scan(0.5 * k, cap, *[chat] * (k % 2)) for k in range(8)]
    assert all(p == [cap[4]] for p in shown[1:])
    eng.cfg.heuristics.danmaku = "off"  # shown on first sight, that is
    scan(10.0, chat)
    assert scan(10.5, (300, 540, 700, 576, "路上一定要小心一点")) == ["路上一定要小心一点"]


@pytest.mark.parametrize("scenes", [
    # right-aligned, typed out
    [(1360 - 45 * n, 740, 1360, 780, "你终于回来了呀博士"[:n]) for n in (2, 5, 9, 9, 9, 9)],
    [(1360 - 44 * n, 740, 1360, 784, "你终于回来了呀博士"[:n]) for n in (2, 5, 8, 9, 9, 9, 9)],
    # a wide line found in two pieces first
    [(700, 740, 1370, 780, "一直写到画面的最右边为止"), (110, 740, 1370, 780, "这是一行特别长的字幕一直写到画面的最右边为止")] +
    [(110, 740, 1370, 780, "这是一行特别长的字幕一直写到画面的最右边为止")] * 4])
def test_a_caption_at_the_edge_that_comes_to_rest_is_shown(monkeypatch, scenes):
    eng, scan = scene_engine(monkeypatch)
    shown = [scan(0.5 * i, s) for i, s in enumerate(scenes)]
    assert shown[-2] == shown[-1] == [scenes[-1][4]]


def test_page_text_beside_the_video_does_not_join_a_caption(monkeypatch):
    """A caption near the edge of the player and a line of the page next to it, at the same height, came
    out as one line."""
    eng, scan = scene_engine(monkeypatch)
    caption, page = (1000, 740, 1360, 780, "我们去那边看看吧"), (1392, 742, 1490, 778, "相关推荐")
    assert [scan(0.5 * k, caption, page) for k in range(4)][1:] == [[caption[4]]] * 3
    # what sticks out of the video a little is still part of it: the area is an estimate
    first, rest = (800, 740, 1100, 780, "我们一起去那"), (1130, 740, 1400, 780, "边看看好吗")
    assert scan(3.0, first, rest) and scan(3.5, first, rest) == ["我们一起去那边看看好吗"]


RIGHT, CENTRED = (1000, 740, 1360, 780, "我们去那边看看吧"), (520, 740, 960, 780, "你确定这样真的可行吗")


def test_without_danmaku_a_caption_at_the_right_edge_does_not_wait(monkeypatch):
    """danmaku: off says that nothing comes in there, so such a caption needs no second look."""
    eng, scan = scene_engine(monkeypatch)
    eng.cfg.heuristics.danmaku = "off"
    scan(0.0)
    assert scan(0.4, RIGHT) == [RIGHT[4]]
    scan(0.8)
    assert scan(1.2, CENTRED) == [CENTRED[4]]


def test_a_centred_caption_after_one_at_the_edge_does_not_wait(monkeypatch):
    """It counted as something that might have come in from there a moment ago."""
    eng, scan = scene_engine(monkeypatch)
    for k in range(60):  # no danmaku for 20 s: captions show at once
        scan(0.4 * k)
    scan(24.0, RIGHT)
    assert scan(24.4, RIGHT) == [RIGHT[4]]
    assert scan(24.8, CENTRED) == [CENTRED[4]]


def test_danmaku_that_stops_because_the_video_is_paused_is_not_a_caption(monkeypatch):
    """One that had only just come in passed for a caption that is complete now, as it stayed where it was."""
    eng, scan = scene_engine(monkeypatch)
    a, b = "哈哈哈哈笑死我了真的", "我也想去玩这个游戏啊"

    def at(t):  # 160 px a second, 32 px a character; b comes in at 1.0 s
        x, y = 1100 - 160 * t, 1380 - 160 * (t - 1.0)
        n = int((1380 - y) // 32)
        out = [(x, 300, x + 320, 332, a)]
        return out + ([(y, 400, min(1380, y + 320), 432, b[:n])] if n >= 1 else [])

    shown = [scan(0.5 * k, *at(0.5 * k)) for k in range(6)]
    shown += [scan(0.5 * k, *at(2.5)) for k in range(6, 14)]  # paused
    assert not any(shown), shown


def test_a_column_well_inside_the_video_is_not_at_its_edge(monkeypatch):
    eng, scan = scene_engine(monkeypatch)
    eng.cfg.heuristics.danmaku = "off"  # shown on first sight
    assert scan(0.0, (1180, 200, 1230, 600, "今日的胜负由我来")) == ["今日的胜负由我来"]


def test_the_best_candidate_is_read_however_many_danmaku_are_taller(monkeypatch):
    """Boxes were read tallest first, 8 a scan: a caption a little lower than 8 danmaku never was."""
    eng, scan = scene_engine(monkeypatch)
    dan = [(150 + 40 * i, 120 + 45 * i, 500 + 40 * i, 155 + 45 * i, f"弹幕弹幕第{i}条弹幕") for i in range(12)]
    for i in range(3):
        picks = scan(0.5 * i, *dan, (540, 760, 940, 792, "我们明天早上见面"))
    assert "我们明天早上见面" in eng.ocr.read and picks[0] == "我们明天早上见面"


def test_text_read_two_ways_is_not_a_spot_where_captions_change():
    """A notice in the picture read now whole, now in part (danmaku crossing it) counted as a new text
    each time, and 3 different texts make a caption spot: it was translated."""
    from subtrans.tracker import Slot

    s = Slot(cx=0, cy=0, h=30, last_seen=0)
    for i in range(10):
        s.add_text(float(i), "内容仅供参考请勿模仿" if i % 2 else "仅供参考请", 85.0)
    assert s.distinct_recent(10.0, 30.0) == 2
    for i, line in enumerate(("我们走吧", "你在哪里", "快跑啊")):
        s.add_text(11.0 + i, line, 85.0)
    assert s.distinct_recent(14.0, 30.0) == 5


def moving_picture(shape, seed, k):
    """A frame of a video: a new picture for each shot (seed), with something moving in it."""
    import cv2

    h, w = shape
    im = cv2.resize(np.random.default_rng(seed).integers(0, 255, (9, 16), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    x = (k * 11) % (w - 40)
    im[h // 3:h // 3 + h // 4, x:x + w // 6] = 255 - im[h // 3:h // 3 + h // 4, x:x + w // 6]
    return im


def test_the_video_area_follows_the_player_to_fullscreen():
    """Scene cuts in the windowed player outlined it, and that was kept for 150 scans after going
    fullscreen: captions at the bottom were outside "the video" and not shown."""
    from subtrans.framediff import FrameDiff

    d = FrameDiff()
    page = np.full((180, 320), 235, np.uint8)
    for k in range(40):
        f = page.copy()
        f[30:140, 24:220] = moving_picture((110, 196), k // 5, k)
        d.update_motion(d.small(f))
        d.video_rect()
    x0, y0, x1, y1 = d.video_rect()
    assert abs(x0 - 24) < 8 and abs(x1 - 220) < 8
    for k in range(40, 65):
        d.update_motion(d.small(moving_picture((180, 320), k // 5, k)))
        d.video_rect()
    x0, y0, x1, y1 = d.video_rect()
    assert x0 < 20 and x1 > 300 and y1 > 160


def test_the_video_area_does_not_shrink_while_the_video_is_paused():
    """The map of where things move faded while nothing did, and where the least had moved, at the bottom
    say, went first: some seconds into a pause the caption was outside "the video" and its translation
    was taken down."""
    from subtrans.framediff import FrameDiff

    d, page = FrameDiff(), np.full((180, 320), 235, np.uint8)
    rng = np.random.default_rng(3)

    def tick(k, plays):
        if plays:  # a third of the picture moves at a time, and its bottom less often
            for y0, y1 in ((20, 110), (110, 140)) if k % 4 == 0 else ((20, 110),):
                move = rng.random((y1 - y0, 196)) < 0.35
                page[y0:y1, 24:220][move] = rng.integers(0, 255, int(move.sum()), np.uint8)
        page[2:6, 300:310] = 255 * (k % 2)  # something small blinks on the page
        d.update_motion(d.small(page.copy()))
        return d.video_rect()

    for k in range(80):
        rect = tick(k, plays=True)
    assert rect[3] >= 134
    assert all(tick(k, plays=False) == rect for k in range(80, 150))
    for k in range(150, 190):  # it plays on
        rect = tick(k, plays=True)
        assert rect[3] >= 126
    assert rect[3] >= 134


def test_a_first_guess_that_was_too_small_grows_on_still_scans_too():
    """Scans come faster than some videos change. One without a change must not put off a better guess."""
    from subtrans.framediff import FrameDiff

    d, page = FrameDiff(), np.full((180, 320), 235, np.uint8)
    rng, seen = np.random.default_rng(3), []
    for k in range(60):
        if k % 2 == 0:  # every other scan nothing has changed
            for y0, x0, y1, x1 in ((30, 120, 90, 220),) if k < 14 else ((20, 24, 140, 220),):
                move = rng.random((y1 - y0, x1 - x0)) < 0.4
                page[y0:y1, x0:x1][move] = rng.integers(0, 255, int(move.sum()), np.uint8)
        d.update_motion(d.small(page.copy()))
        seen.append(d.video_rect())
    small = next(k for k, r in enumerate(seen) if r is not None)
    assert seen[small][0] > 100  # the first guess
    raw_right = next(k for k in range(60) if seen[k] is not None and seen[k][0] < 40)
    assert raw_right <= 14 + 6 + FrameDiff().switch_after  # moved there, warmed up, and held for five scans


@pytest.mark.parametrize("every", [4, 10, 20])
def test_fullscreen_with_still_pictures_is_noticed_within_three_changes(every):
    """Each cut then changes the whole screen, not just the player's old place. Those cuts counted no more
    than a menu, and with still pictures the captions were looked for in the old place for a minute."""
    from subtrans.framediff import FrameDiff

    d, page, right = FrameDiff(), np.full((180, 320), 235, np.uint8), None
    for k in range(80 + 3 * every):
        if k < 80:
            f = page.copy()
            f[30:138, 20:212] = moving_picture((108, 192), k // every, 0)
        else:
            f = moving_picture((180, 320), 1000 + k // every, 0)
        d.update_motion(d.small(f))
        rect = d.video_rect()
        if k == 79:
            assert rect is not None and abs(rect[2] - 212) < 8 and abs(rect[3] - 138) < 8
    assert rect is None or (rect[2] > 300 and rect[3] > 170)  # None: the whole screen


def test_a_look_at_another_window_does_not_lose_the_video():
    from subtrans.framediff import FrameDiff

    d, page = FrameDiff(), np.full((180, 320), 235, np.uint8)
    page[30:138, 20:212] = moving_picture((108, 192), 1, 0)
    other = moving_picture((180, 320), 77, 0)
    for k in range(60):
        page[30:138, 20:212] = moving_picture((108, 192), k // 12, 0)
        d.update_motion(d.small(page.copy()))
        before = d.video_rect()
    for f in [other] * 8 + [page] * 8:  # still pictures: nothing else tells where it is
        d.update_motion(d.small(f.copy()))
        assert d.video_rect() == before


def test_a_live_chat_beside_still_pictures_is_not_the_video():
    """Its new lines counted as "the video is somewhere else now"."""
    from subtrans.framediff import FrameDiff

    d, page = FrameDiff(), np.full((180, 320), 235, np.uint8)
    rng = np.random.default_rng(5)
    for k in range(90):
        page[20:141, 10:225] = moving_picture((121, 215), 50 + k // 20, 0)  # a held picture, a cut every 20
        if k % 3 == 0:  # a new line in the chat
            page[10:160, 245:310] = np.roll(page[10:160, 245:310], -14, axis=0)
            page[146:160, 245:310] = rng.integers(0, 255, (14, 65), np.uint8)
        d.update_motion(d.small(page.copy()))
        rect = d.video_rect()
        if k >= 45:
            assert rect is not None and abs(rect[0] - 10) < 8 and abs(rect[2] - 225) < 8, (k, rect)


def test_a_dialog_opened_and_closed_is_not_the_video():
    """Over a held picture, opening and closing it are two changes of the same rectangle, which is
    what two scene cuts look like."""
    from subtrans.framediff import FrameDiff

    d = FrameDiff()
    for k in range(30):
        d.update_motion(d.small(moving_picture((180, 320), k // 6, k)))
        d.video_rect()
    held = moving_picture((180, 320), 4, 29)
    before = d.video_rect()
    dialog = held.copy()
    dialog[43:137, 85:235] = 250
    for f in (held, held, dialog, dialog, dialog, held, held, held):
        d.update_motion(d.small(f))
        d.video_rect()
    assert d.video_rect() == before


# ------------------------------------------------------------------ captions on screen
LOW, SIDE = (500, 950, 1400, 1020), (150, 300, 420, 390)


@pytest.mark.parametrize("first, then", [("是吗", "是的"), ("你在哪里", "你在干嘛"), ("我知道了", "我不知道")])
def test_a_short_line_sharing_half_its_characters_is_a_new_line(first, then):
    """It was taken for a misreading of the line before it, however sure the reading was, and that
    line's translation stayed up."""
    from subtrans.engine import SubtitleState

    st = SubtitleState(load_config(use_state=False).subtitle)
    assert st.update(first, 0.0, LOW, conf=0.99) == first
    events = [st.update(then, 0.4 * i, LOW, conf=0.99) for i in range(1, 4)]
    assert then in events[:2] and events.count(then) == 1
    # one odd reading in between isn't enough, and an unsure one is still a misreading
    st = SubtitleState(load_config(use_state=False).subtitle)
    st.update(first, 0.0, LOW, conf=0.99)
    assert st.update(then, 0.4, LOW, conf=0.99) is None and st.update(first, 0.8, LOW, conf=0.99) is None
    assert [st.update(then, 0.8 + 0.4 * i, LOW, conf=0.6) for i in range(1, 6)] == [None] * 5


def test_a_new_line_waiting_for_its_second_look_gets_it_at_once(monkeypatch):
    """是吗 -> 是的 on a still picture: nothing changes after it, so the next scan was up to 2 s away."""
    import subtrans.pipeline as pl
    from subtrans.capture import Capturer
    from subtrans.scoring import SubtitlePick

    seen, forced = [], []

    def process(frame, t, debug=False, locked=False, force=False):
        forced.append(force)
        ran = force or len(forced) in (1, 3)  # the line changes at the third tick, and then nothing does
        text = "是吗" if len(forced) < 3 else "是的"
        pick = SubtitlePick(text=text, lines=[text], rect=(100, 300, 200, 340), score=9.0, indices=[0], line_height=40.0, conf=0.99)
        return FrameResult(t=t, frame_w=640, frame_h=360, ocr_ran=ran, pick=pick, picks=[pick], video_rect=None)

    engine = MagicMock()
    engine.process.side_effect = process
    monkeypatch.setattr(Capturer, "grab", lambda self, rect: np.zeros((360, 640, 3), np.uint8))
    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: MagicMock())
    monkeypatch.setattr(pl, "SubtitleEngine", lambda cfg, ocr: engine)
    cfg = load_config(use_state=False)
    cfg.capture.interval_s = 0.02
    pipe = Pipeline(cfg, lambda text, kind, rect, slot: seen.append(text) if kind == "new" else None)
    pipe.start()
    deadline = time.monotonic() + 5
    while len(seen) < 2 and len(forced) < 40 and time.monotonic() < deadline:
        time.sleep(0.01)
    pipe.stop()
    assert seen[:2] == ["是吗", "是的"] and forced.index(True) == 3


def test_a_caption_with_a_danmaku_against_it_is_not_a_new_line():
    """Read surely, and much the same twice: the caption with the danmaku stayed up after the danmaku
    had gone, because the caption alone is a piece of it."""
    from subtrans.engine import SubtitleState

    for both in ("哈哈哈哈这里到底是什么地方", "这里到底是什么地方哈哈哈哈"):
        st = SubtitleState(load_config(use_state=False).subtitle)
        for i in range(8):
            st.update("这里到底是什么地方", 0.4 * i, LOW, conf=0.99)
        assert [st.update(both, 3.2 + 0.4 * i, LOW, conf=0.99) for i in range(4)] == [None] * 4


def test_misread_letters_do_not_make_a_new_line():
    """The confidence is that of the Chinese characters: it says nothing about an S read as 5."""
    from subtrans.engine import SubtitleState

    st = SubtitleState(load_config(use_state=False).subtitle)
    st.update("PRTS系统", 0.0, LOW, conf=0.99)
    assert [st.update(s, 0.4 * i, LOW, conf=0.99) for i, s in enumerate(["PRT5系统"] * 3, 1)] == [None] * 3


def test_the_second_sighting_of_a_new_line_is_a_second_look():
    """Between scans the last picks come again: nothing has been read a second time."""
    slots = CaptionSlots(load_config(use_state=False).subtitle)
    slots.update([("是吗", LOW, 0.99)], 0.0)
    new = [("是的", LOW, 0.99)]
    assert slots.update(new, 0.4) == [] and slots.update(new, 0.8, looked=False) == []
    assert [e[1] for e in slots.update(new, 1.2)] == ["是的"]


def test_a_short_caption_elsewhere_is_not_a_piece_of_the_last_long_one():
    """博士！ beside a character was matched to 博士你终于回来了 at the bottom, by its text alone: the long
    line stayed up after it had ended, and the short one was taken down."""
    slots = CaptionSlots(load_config(use_state=False).subtitle)
    long, short = ("博士你终于回来了", LOW, 0.99), ("博士！", SIDE, 0.99)
    slots.update([long, short], 0.0)
    assert slots.update([short, long], 0.4) == []  # listed the other way round
    events = [e for i in range(2, 12) for e in slots.update([short], 0.4 * i)]
    assert [e[1] for e in events] == [""] and [s.current for s in slots.slots.values()] == ["博士！"]


def test_a_surer_reading_does_not_take_another_caption_down():
    slots = CaptionSlots(load_config(use_state=False).subtitle)
    slots.update([("溥士人呢？", LOW, 0.58), ("小猫快过来罢！", SIDE, 0.99)], 0.0)
    assert [e[1] for e in slots.update([("博士人呢？", LOW, 0.99)], 0.4)] == ["博士人呢？"]  # the other: missed once
    assert slots.update([("博士人呢？", LOW, 0.99), ("小猫快过来罢！", SIDE, 0.99)], 0.8) == []


def scored(boxes, video=(0, 0, 1920, 1080)):
    from subtrans.config import Config
    from subtrans.scoring import Scorer

    for b in boxes:
        b.features.update(hits=3.0, slot_distinct=3.0)
    return Scorer(Config().heuristics).score_all(boxes, video, None, video_known=True)


def test_columns_are_joined_only_side_by_side_and_read_from_the_right():
    pair = scored([box(700, 150, 760, 450, "今日的胜负"), box(620, 150, 680, 450, "由我来决定")])
    assert [p.text for p in pair] == ["今日的胜负由我来决定"]
    apart = scored([box(440, 150, 500, 450, "阿米娅胜利"), box(700, 150, 760, 450, "今日的胜负")])
    assert sorted(p.text for p in apart) == ["今日的胜负", "阿米娅胜利"]  # the gap was measured in column heights


def test_only_something_narrow_is_a_captions_punctuation():
    caption, dots, danmaku = (box(424, 900, 941, 992, "我们明天早上见"), box(960, 900, 1110, 992), box(960, 900, 1700, 992))
    dots.text = danmaku.text = ""
    assert scored([caption, dots])[0].rect[2] == 1110
    assert scored([box(424, 900, 941, 992, "我们明天早上见"), danmaku])[0].rect[2] == 941  # an English danmaku, cleaned away


def test_a_vertical_caption_keeps_its_width_when_latin_is_cut_off():
    from subtrans.ocr import OcrEngine

    b = box(1085, 53, 1174, 599, "Amiya胜利了")
    info = SimpleNamespace(words=[list("Amiya胜利了")], word_cols=[[2, 6, 10, 14, 18, 26, 34, 42]], line_txt_len=48)
    OcrEngine._trim_mixed(b, b.text, info, np.zeros((89, 546, 3), np.uint8))  # read lying on its side
    assert b.text == "胜利了" and b.rect == (1085, 53, 1174, 599)


def test_a_caption_beside_the_speaker_stays_while_the_video_is_paused():
    b = box(300, 300, 700, 390, "这个真的好好吃")
    b.flags.add("static")
    assert [p.text for p in scored([b])] == ["这个真的好好吃"]  # 3 lines were seen there: not page text


def test_an_offcentre_caption_waiting_for_a_second_look_gets_it_at_once(monkeypatch):
    """On a still picture the next look came up to 2 s later."""
    eng, scan = scene_engine(monkeypatch, video=(0, 0, 1500, 900))
    a, b = (200, 200, 900, 270, "小猫快过来这里吧朋友"), (200, 200, 480, 270, "嘿嘿真香", 0.8)
    for i in range(4):
        scan(0.5 * i, a)
    scan(2.0, b)
    assert eng._confirm_next


@pytest.mark.parametrize("text, fixed", [("令天才知道这件事", "今天才知道这件事"), ("令天地铁好挤", "今天地铁好挤"),
                                         ("令天空气真好", "今天空气真好"), ("令后人类要怎么办", "今后人类要怎么办"),
                                         ("别打一", "别打——"), ("你太孤独一", "你太孤独——"), ("这就是答案一", "这就是答案——")])
def test_ordinary_misreadings_are_still_fixed(text, fixed):
    from subtrans.ocrfix import clean_ocr

    assert clean_ocr(text) == fixed


@pytest.mark.parametrize("text", ["买一送一", "三缺一", "百里挑一", "选项一", "令年轻人着迷的游戏", "令日本震惊的消息",
                                  "令后人敬仰", "令天才也头疼", "令晚辈汗颜"])
def test_ordinary_phrases_are_left_alone(text):
    from subtrans.ocrfix import clean_ocr

    assert clean_ocr(text) == text


def test_a_locked_band_cut_to_a_sliver_does_not_apply(monkeypatch):
    from subtrans.capture import Capturer

    fake_window_capture(monkeypatch, [(11, "bilibili")])
    cfg = load_config(use_state=False)
    cfg.capture.source, cfg.capture.window_title = "window", "bilibili"
    cfg.lock.locked_rect, cfg.lock.locked_relative_to_window = [0, 880, 1600, 100], True
    cap = Capturer("mss")
    for height, locked in ((1000, True), (960, True), (900, False)):
        monkeypatch.setattr(win32, "window_rect", lambda h: (100, 50, 1600, height))
        assert cap.capture_rect(cfg.capture, cfg.lock, True)[3] is locked, height
    cap.close()


# ------------------------------------------------------------------ work that needn't be done
class CountingOcr(SceneOcr):
    """Notes the size of every picture it's asked to search. Finds the scene's boxes that are in it
    (the scene is in screen pixels; a crop is told from the whole screen by its size)."""

    def __init__(self, crop=None):
        super().__init__()
        self.searched, self.crop = [], crop

    def detect(self, frame):
        self.last_timings = {"det": 0.01}
        self.searched.append(frame.shape[:2])
        if self.crop and frame.shape[:2] == (self.crop[3] - self.crop[1], self.crop[2] - self.crop[0]):
            x0, y0, x1, y1 = self.crop
            return [box(max(s[0], x0) - x0, max(s[1], y0) - y0, min(s[2], x1) - x0, min(s[3], y1) - y0)
                    for s in self.scene if s[0] < x1 and s[2] > x0 and s[1] < y1 and s[3] > y0]
        f = frame.shape[1] / 1600
        return [box(*(v * f for v in s[:4])) for s in self.scene]


def test_a_picture_that_has_not_changed_at_all_is_not_searched_again():
    """The second look at a new caption, and the scan every 2 s of a still screen, searched the same
    picture for text again (300 ms)."""
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    ocr = CountingOcr()
    ocr.scene = [(400, 780, 1200, 830, "我们明天早上在这里见面")]
    eng = SubtitleEngine(Config(), ocr)
    frame = np.random.default_rng(0).integers(0, 255, (900, 1600, 3), np.uint8)
    first = eng.process(frame, t=0.0, force=True)
    again = eng.process(frame.copy(), t=0.5, force=True)
    assert len(ocr.searched) == 1 and again.ocr_ran
    assert [b.rect for b in again.boxes] == [b.rect for b in first.boxes] and again.boxes[0] is not first.boxes[0]
    assert [p.text for p in again.picks] == ["我们明天早上在这里见面"] and again.timings["det"] == 0
    frame = frame.copy()
    frame[450, 800] ^= 1  # any difference at all counts
    eng.process(frame, t=1.0, force=True)
    assert len(ocr.searched) == 2


def test_the_page_around_the_video_is_searched_only_when_it_changes(monkeypatch):
    """With a player in a page, the page around it is searched on a small copy of the screen, every
    time, though it hardly ever changes while the video plays."""
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    video, crop = (200, 100, 1200, 700), (180, 80, 1220, 720)
    ocr = CountingOcr(crop)
    eng = SubtitleEngine(Config(), ocr)
    monkeypatch.setattr(eng.diff, "video_rect", lambda: video)
    rng = np.random.default_rng(0)
    page = rng.integers(0, 255, (900, 1600, 3), np.uint8)
    title = (300, 760, 700, 800, "视频的标题在这里")
    inner, both = [(640, 1040)], [(640, 1040), (360, 640)]

    def scan(t, *scene, page=page):
        ocr.scene, ocr.searched = [*scene, title], []
        f = page.copy()
        f[video[1]:video[3], video[0]:video[2]] = rng.integers(0, 255, (600, 1000, 3), np.uint8)
        boxes = eng.process(f, t=t, force=True).boxes
        assert title[:4] in [tuple(round(v / 4) * 4 for v in b.rect) for b in boxes]
        return ocr.searched

    assert scan(0.0) == both
    assert scan(0.5) == inner and scan(1.0, (400, 600, 900, 640, "小猫快过来这里")) == inner
    other = page.copy()
    other[820:840, 100:200] = 7
    assert scan(1.5, page=other) == both and scan(2.0, page=other) == inner
    # a line cut off by the edge of the crop: the page pass says how far it goes
    long = (100, 600, 900, 640, "这一行字幕比估计的视频区域还要宽")
    assert scan(2.5, long, page=other) == both and scan(3.0, long, page=other) == both
    assert scan(3.5, page=other) == both and scan(4.0, page=other) == inner


def test_boxes_read_side_by_side_read_the_same_as_one_by_one():
    from PIL import Image, ImageDraw, ImageFont

    from subtrans.ocr import OcrEngine
    from subtrans.samples import FONT_BOLD

    lines = ["我们明天早上在这里见面", "小猫快过来", "第三集", "这是一行特别长的字幕一直写到画面的最右边为止", "Amiya胜利了", "你好"]
    im = Image.new("RGB", (1400, 600), (60, 80, 100))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(FONT_BOLD), 48)
    for i, s in enumerate(lines):
        d.text((20, 20 + 90 * i), s, font=font, fill="white", stroke_width=3, stroke_fill="black")
    frame = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
    ocr = OcrEngine()
    together, alone = ocr.detect(frame), ocr.detect(frame)
    assert len(together) == len(lines)
    ocr.recognize(frame, together)
    for b in alone:
        ocr.recognize(frame, [b])
    assert sorted(b.text for b in together) == sorted(["胜利了" if s[0] == "A" else s for s in lines])
    assert [(b.text, b.rec_score, b.min_conf, b.rect) for b in together] == [(b.text, b.rec_score, b.min_conf, b.rect) for b in alone]


def test_fewer_boxes_are_read_at_once_beside_the_local_model(monkeypatch):
    """4 at once made a line translating on the same CPU 15% slower, 2 at once 3%."""
    import subtrans.pipeline as pl
    from subtrans.config import Config

    made = []
    monkeypatch.setattr(pl, "OcrEngine", lambda **kw: made.append(kw["at_once"]) or MagicMock())
    cfg = Config()
    for backend, layers in (("local", 0), ("local", 99), ("google", 0)):
        cfg.translate.backend, cfg.translate.local.gpu_layers = backend, layers
        pl.make_ocr(cfg, 0)
    assert made == [2, 4, 4]


def test_the_local_model_on_the_cpu_leaves_the_graphics_card_alone():
    """llama.cpp's Vulkan build kept the model where the graphics card could reach it even with no layers
    on the card, which rules out its faster layout for the CPU: up to 0.14 s more for each line."""
    from subtrans.config import LocalCfg
    from subtrans.translate.local import LocalLLMTranslator

    cpu = LocalLLMTranslator(LocalCfg(gpu_layers=0)).server_cmd(1234)
    assert cpu[cpu.index("--device") + 1] == "none"
    assert "--device" not in LocalLLMTranslator(LocalCfg(gpu_layers=99)).server_cmd(1234)
