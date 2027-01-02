"""Regressions for the 1.6.0 bug review: pausing, sources going away, locks that no longer fit,
window lookup, malformed files, translation cache tags, local-model edge cases."""
from __future__ import annotations

import json
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from subtrans import win32
from subtrans.capture import Capturer
from subtrans.config import CaptureCfg, HeuristicsCfg, LocalCfg, LockCfg, load_config
from subtrans.engine import CaptionSlots
from subtrans.ocr import TextBox
from subtrans.pipeline import Pipeline
from subtrans.scoring import Scorer
from subtrans.translate import TranslationCache, TranslationError, TranslationService
from subtrans.translate.base import Translator
from subtrans.translate.local import LocalLLMTranslator


def box(x0, y0, x1, y1, text=None, score=0.98) -> TextBox:
    poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return TextBox(poly=poly, text=text, rec_score=score if text else 0.0)


# ------------------------------------------------------------------ pausing / clearing
def test_pause_clears_every_caption_and_resume_shows_the_line_again():
    calls = []
    cfg = load_config(use_state=False)
    pipe = Pipeline(cfg, lambda text, kind, rect, slot: calls.append((text, kind, rect, slot)))  # 4 args, like the GUI
    state = CaptionSlots(cfg.subtitle)
    state.update([("上面的字幕", (100, 50, 600, 120)), ("下面的字幕", (100, 900, 600, 970))], 0.0)
    pipe.set_paused(True)  # used to call on_subtitle with 3 arguments: TypeError in the GUI
    assert calls == []  # the worker does it
    pipe._handle_commands(MagicMock(), MagicMock(), MagicMock(), state)
    assert sorted(c[3] for c in calls) == [0, 1] and all(c[:3] == ("", "clear", None) for c in calls)
    # after Resume, the line still on screen is shown (and translated) again
    events = state.update([("下面的字幕", (100, 900, 600, 970))], 5.0)
    assert [(text, rect) for _, text, rect in events] == [("下面的字幕", (100, 900, 600, 970))]


def test_a_failed_screen_grab_does_not_stop_scanning(monkeypatch):
    """A grab can fail (lock screen, UAC prompt, display change): the scanning thread used to end."""
    import subtrans.pipeline as pl

    class FlakyCapturer:
        made = 0

        def __init__(self, method="mss"):
            FlakyCapturer.made += 1
            self.method, self.notice, self.grabs, self.window = method, "", 0, (None, "")

        def capture_rect(self, cfg, lock, locked):
            return (0, 0, 640, 360), (0, 0, 640, 360), "fake screen", False

        def grab(self, rect):
            self.grabs += 1
            if FlakyCapturer.made == 1:  # the first grabber always fails; its replacement works
                raise OSError("BitBlt failed")
            return np.zeros((360, 640, 3), np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(pl, "Capturer", FlakyCapturer)
    statuses = []
    cfg = load_config(use_state=False)
    pipe = Pipeline(cfg, lambda *a: None, on_status=statuses.append)
    pipe.start()
    deadline = time.monotonic() + 60
    while pipe.last_result is None and time.monotonic() < deadline:
        time.sleep(0.1)
    pipe.stop()
    assert pipe.last_result is not None, statuses  # scanning went on after the failures
    assert any("scan failed" in s for s in statuses) and FlakyCapturer.made >= 2


# ------------------------------------------------------------------ capture
@pytest.fixture
def cap():
    c = Capturer("mss")
    yield c
    c.close()


def test_a_lock_that_no_longer_fits_is_not_applied(cap):
    src = CaptureCfg(source="region", region=[0, 0, 800, 600])
    fits = LockCfg(locked_rect=[0, 400, 800, 120])
    rect, _, desc, lock_on = cap.capture_rect(src, fits, locked=True)
    assert lock_on and rect == (0, 400, 800, 120) and desc.endswith("(locked)")
    gone = LockCfg(locked_rect=[90000, 90000, 800, 120])  # e.g. on a monitor that was unplugged
    rect, _, desc, lock_on = cap.capture_rect(src, gone, locked=True)
    assert not lock_on and rect == (0, 0, 800, 600) and "outside" in desc


def test_the_captured_window_is_kept_when_its_title_changes(cap, monkeypatch):
    finds = []
    monkeypatch.setattr(win32, "find_window", lambda title: finds.append(title) or 42)
    monkeypatch.setattr(win32, "is_window", lambda hwnd: hwnd == 42)
    state = {"rect": (10, 20, 1600, 900)}
    monkeypatch.setattr(win32, "window_rect", lambda hwnd: state["rect"])
    monkeypatch.setattr(win32, "is_minimised", lambda hwnd: state["rect"] is None)
    cfg = CaptureCfg(source="window", window_title="视频一_哔哩哔哩_bilibili - Google Chrome")
    assert cap.source_rect(cfg)[0] == (10, 20, 1600, 900)
    state["rect"] = None  # minimised (and meanwhile the tab moved on to another video)
    rect, desc = cap.source_rect(cfg)
    assert rect is None and "minimised" in desc
    state["rect"] = (10, 20, 1600, 900)
    assert cap.source_rect(cfg)[0] == (10, 20, 1600, 900)
    assert len(finds) == 1  # never looked up by its (old) title again


def test_a_saved_window_title_falls_back_to_the_same_program(monkeypatch):
    wins = [(1, "下一个视频_哔哩哔哩_bilibili - Google Chrome"), (2, "Notes - Notepad")]
    monkeypatch.setattr(win32, "list_windows", lambda: wins)
    assert win32.find_window("上一个视频_哔哩哔哩_bilibili - Google Chrome") == 1
    wins.append((3, "Mail - Google Chrome"))  # two Chrome windows: don't guess
    assert win32.find_window("上一个视频_哔哩哔哩_bilibili - Google Chrome") is None


# ------------------------------------------------------------------ malformed files
@pytest.mark.parametrize("content", ["[]", '"x"', '{"overlay": null, "capture": {"monitor": 1}}'])
def test_malformed_state_json_is_ignored(tmp_path, content):
    state = tmp_path / "state.json"
    state.write_text(content, encoding="utf-8")
    cfg = load_config(state_path=state)
    assert cfg.overlay is not None
    cfg.set("overlay.font_size", 30)  # used to raise AttributeError
    cfg.save_state()
    assert json.loads(state.read_text(encoding="utf-8"))["overlay"]["font_size"] == 30


@pytest.mark.parametrize("content", ["[1, 2]", "null", '{"google:en|你好": 5}'])
def test_malformed_translation_cache_is_ignored(tmp_path, content):
    path = tmp_path / "translation_cache.json"
    path.write_text(content, encoding="utf-8")
    assert len(TranslationCache(path)) == 0  # used to raise TypeError at start-up


# ------------------------------------------------------------------ translation cache tags
class FallingBack(Translator):
    """Like the Google backend while Google refuses this network: answers come from a fallback."""
    name = "primary"

    def __init__(self):
        self.blocked = True
        self.calls = 0

    def translate(self, text, context):
        return self.translate_tagged(text, context)[0]

    def translate_tagged(self, text, context):
        self.calls += 1
        return (f"fallback:{text}", "fallback:en") if self.blocked else (f"primary:{text}", self.cache_tag)

    def lookup_tags(self):
        return [self.cache_tag, "fallback:en"] if self.blocked else [self.cache_tag]


def test_fallback_answers_are_cached_under_the_fallback_not_the_primary():
    results = []
    tr = FallingBack()
    svc = TranslationService(tr, TranslationCache(None), lambda s, o, e, g: results.append(o))
    svc.submit("你好", 0)
    deadline = time.monotonic() + 3
    while not results and time.monotonic() < deadline:
        time.sleep(0.02)
    assert results == ["fallback:你好"]
    assert svc.cache.get("fallback:en", "你好") == "fallback:你好" and svc.cache.get("primary", "你好") is None
    svc.submit("你好", 0)  # still blocked: the fallback's answer is reused
    assert results[-1] == "fallback:你好" and tr.calls == 1
    tr.blocked = False  # the primary answers again: it gets asked, not served the fallback's line
    svc.submit("你好", 1)
    deadline = time.monotonic() + 3
    while results[-1] != "primary:你好" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert results[-1] == "primary:你好"
    svc.close()


# ------------------------------------------------------------------ watermark memory
def test_corner_text_is_only_learnt_once_the_video_is_known():
    s = Scorer(HeuristicsCfg())
    screen = (0.0, 0.0, 2256.0, 1504.0)
    for _ in range(3):  # a tab title in the screen's top-left before the video area is known
        tab = box(10, 10, 200, 40, "为什么博士")
        tab.features.update({"hits": 5.0, "slot_distinct": 1.0})
        s.score_all([tab], screen, None, video_known=False)
    assert s._corner_texts == {}
    video = (126.0, 423.0, 1536.0, 1212.0)
    cap = box(150, 440, 600, 520, "为什么博士")  # a big caption in the video's top-left corner
    cap.features.update({"hits": 3.0, "slot_distinct": 3.0})
    assert [p.text for p in s.score_all([cap], video, None, video_known=True)] == ["为什么博士"]


# ------------------------------------------------------------------ local model
def test_local_model_into_japanese_is_not_mistaken_for_an_echo(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg(), target="ja")
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "博士、今日は元気ですか")
    assert tr.translate("博士，你今天还好吗", []) == "博士、今日は元気ですか"
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "博士，你今天还好吗")  # a real echo
    with pytest.raises(TranslationError):
        tr.translate("博士，你今天还好吗", [])


def test_a_closed_local_model_never_starts_its_server_again(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg())
    started = []
    monkeypatch.setattr("subtrans.translate.local.subprocess.Popen", lambda *a, **k: started.append(a))
    tr.close()
    with pytest.raises(TranslationError):
        tr._ensure_server()
    assert started == []


# ------------------------------------------------------------------ OCR threads follow the translator
def test_ocr_threads_follow_where_the_local_model_runs():
    from subtrans.pipeline import ocr_threads

    cfg = load_config(use_state=False)
    cfg.translate.backend, cfg.translate.local.gpu_layers = "local", 0
    assert ocr_threads(cfg) == 4  # shares the CPU with the model
    cfg.translate.local.gpu_layers = 99
    assert ocr_threads(cfg) == 0  # model on the GPU: onnxruntime's default
    cfg.translate.backend, cfg.translate.local.gpu_layers = "google", 0
    assert ocr_threads(cfg) == 0
    cfg.ocr.threads = 6
    assert ocr_threads(cfg) == 6  # set by hand: always that


def test_switching_the_gpu_in_settings_reloads_ocr_with_the_right_threads(monkeypatch):
    """OCR picked its thread count once at start-up, so turning the GPU off mid-session left OCR on
    the default count next to the model's 4 threads until the app was restarted."""
    import subtrans.pipeline as pl

    made = []
    monkeypatch.setattr(pl, "make_ocr", lambda cfg, threads: made.append(threads) or f"ocr{threads}")
    cfg = load_config(use_state=False)
    cfg.translate.backend, cfg.translate.local.gpu_layers = "local", 99
    pipe = Pipeline(cfg, lambda *a: None)
    engine = MagicMock()
    cfg.set("translate.local.gpu_layers", 0)  # what the Settings checkbox does
    assert pipe._reload_ocr(engine, 0) == 4 and engine.ocr == "ocr4" and made == [4]

    def broken(cfg, threads):
        raise RuntimeError("no memory")
    monkeypatch.setattr(pl, "make_ocr", broken)
    cfg.set("translate.local.gpu_layers", 99)
    assert pipe._reload_ocr(engine, 4) == 0 and engine.ocr == "ocr4"  # keeps the OCR that works, no retry loop


# ------------------------------------------------------------------ 1.9.0 settings files
def test_state_json_is_replaced_whole_and_only_when_it_changed(tmp_path, monkeypatch):
    """state.json was truncated and rewritten in place every minute, by two threads: a crash
    mid-write lost the overlay position, locked region and every Settings choice."""
    import subtrans.config as config

    cfg = load_config(tmp_path / "config.yaml", tmp_path / "state.json")
    writes = []
    real = config.write_atomic
    monkeypatch.setattr(config, "write_atomic", lambda p, text: (writes.append(text), real(p, text)))
    cfg.set("overlay.font_size", 30)
    cfg.save_state()
    cfg.save_state()  # nothing changed since: the minute timer doesn't write it again
    assert len(writes) == 1
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8")) == {"overlay": {"font_size": 30}}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]  # no temporary file left


def test_danmaku_off_in_config_yaml_means_off(tmp_path):
    """YAML reads a bare off / on as false / true, which matched neither and silently meant auto."""
    path = tmp_path / "config.yaml"
    for word in ("off", "on", "auto"):
        path.write_text(f"heuristics:\n  danmaku: {word}\n", encoding="utf-8")
        assert load_config(path, tmp_path / "state.json").heuristics.danmaku == word
