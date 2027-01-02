"""Translation service (parallel requests, early translation) and the free-backend fallback.
No network: translators are fakes or have their HTTP session stubbed."""
from __future__ import annotations

import threading
import time

import numpy as np

from subtrans.config import HeuristicsCfg
from subtrans.ocr import TextBox
from subtrans.scoring import Scorer
from subtrans.translate import TranslationCache, TranslationService
from subtrans.translate.base import Translator


class FakeTranslator(Translator):
    name = "fake"

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self.delays = delays or {}
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def translate(self, text: str, context: list[str]) -> str:
        with self._lock:
            self.calls.append(text)
        time.sleep(self.delays.get(text, 0.05))
        return f"EN({text})"


def make_service(tr):
    results: list[tuple[str, str, str | None, float]] = []
    done = threading.Event()

    def cb(src, out, err, generation):
        results.append((src, out, err, time.monotonic()))
        done.set()

    return TranslationService(tr, TranslationCache(None), cb, max_workers=3), results, done


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_slow_line_does_not_hold_up_the_next_one():
    tr = FakeTranslator({"慢": 1.0, "快": 0.05})
    svc, results, _ = make_service(tr)
    t0 = time.monotonic()
    svc.submit("慢")
    time.sleep(0.05)
    svc.submit("快")  # newer subtitle while the slow one is still running
    assert wait_for(lambda: any(r[0] == "快" for r in results))
    fast_at = next(r[3] for r in results if r[0] == "快") - t0
    assert fast_at < 0.5, f"fast line waited {fast_at:.2f}s behind the slow one"
    time.sleep(1.1)
    assert [r[0] for r in results] == ["快"]  # the stale slow result is cached but not shown
    assert svc.cache.get("fake", "慢") == "EN(慢)"
    svc.close()


def test_prefetch_makes_submit_instant_and_never_translates_twice():
    tr = FakeTranslator({"你好": 0.3})
    svc, results, _ = make_service(tr)
    svc.prefetch("你好")  # seen once, not confirmed yet
    time.sleep(0.1)
    svc.submit("你好")  # confirmed while the prefetch is still running
    assert wait_for(lambda: len(results) == 1)
    assert tr.calls == ["你好"]
    svc.submit("你好")  # later repeats come from the cache
    assert len(results) == 2 and tr.calls == ["你好"]
    svc.close()


def test_prefetch_result_is_not_shown_unless_it_becomes_the_subtitle():
    tr = FakeTranslator()
    svc, results, _ = make_service(tr)
    svc.prefetch("前方高能")  # e.g. a danmaku that never gets confirmed
    time.sleep(0.2)
    assert results == [] and tr.calls == ["前方高能"]
    svc.close()


def test_google_block_falls_back_to_mymemory_fast(monkeypatch):
    from subtrans.translate import backends

    class Resp:
        def __init__(self, status, payload=None):
            self.status_code = status
            self._payload = payload
            self.text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    calls = []

    class Session:
        def get(self, url, params=None, allow_redirects=True, timeout=None):
            calls.append(url)
            if "google" in url:
                return Resp(302)  # the 'sorry' redirect
            return Resp(200, {"responseStatus": 200, "responseData": {"translatedText": "Hello"}})

    monkeypatch.setattr(backends, "http_session", lambda: Session())
    g = backends.GoogleTranslator()
    assert g.translate("你好", []) == "Hello"
    assert g.translate("你好", []) == "Hello"
    assert sum("google" in u for u in calls) == 1  # blocked once, then skipped during the cooldown


def test_scorer_exposes_unconfirmed_line_for_early_translation():
    s = Scorer(HeuristicsCfg())
    poly = np.array([[640, 900], [1280, 900], [1280, 960], [640, 960]], np.float32)
    b = TextBox(poly=poly, text="我们明天早上八点见面", rec_score=0.98)
    b.features["hits"] = 1  # first sighting
    assert s.score([b], (0, 0, 1920, 1080), None) is None  # not shown yet...
    assert s.pending_text == "我们明天早上八点见面"  # ...but translation can start


def test_follow_geometry_covers_the_original_and_stays_on_screen():
    from subtrans.ui.overlay import follow_geometry

    screen = (0, 0, 1504, 1003)
    target = (300, 820, 500, 45)  # Chinese subtitle, logical px
    x, y, w, h = follow_geometry(target, (300, 40), screen, margin=8)  # English shorter than the Chinese
    assert x <= 300 - 8 and x + w >= 800 + 8 and y <= 820 - 8 and y + h >= 865 + 8
    assert abs((x + w / 2) - 550) <= 1  # centred on it
    x, y, w, h = follow_geometry((1300, 960, 180, 40), (600, 90), screen)  # near the corner
    assert x + w <= 1504 and y + h <= 1003 and x >= 0 and y >= 0


# ------------------------------------------------------------ local (offline) translator
import pytest  # noqa: E402

from subtrans.config import LocalCfg  # noqa: E402
from subtrans.translate import TranslationError  # noqa: E402
from subtrans.translate.local import LocalLLMTranslator  # noqa: E402


def test_local_clean_strips_quotes_labels_and_extra_lines():
    c = LocalLLMTranslator.clean
    assert c('"Are you sure this plan works?"') == "Are you sure this plan works?"
    assert c("Translation: Wait, what did you just say?\n(Note: casual tone)") == "Wait, what did you just say?"
    assert c("“This is amazing!”") == "This is amazing!"
    assert c("let's meet at the school gate.") == "Let's meet at the school gate."


def test_local_not_available_without_files(tmp_path):
    tr = LocalLLMTranslator(LocalCfg(server_exe=str(tmp_path / "nope.exe"), model=str(tmp_path / "nope.gguf")))
    ok, why = tr.available()
    assert not ok and "llama-server not found" in why


def test_local_retries_when_the_model_echoes_chinese(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg())
    replies = iter(["下次再迟到我就不等你了", "If you're late again, I won't wait for you."])
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: next(replies))
    assert tr.translate("下次再迟到我就不等你了", []) == "If you're late again, I won't wait for you."
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "下次再迟到我就不等你了")
    with pytest.raises(TranslationError):
        tr.translate("下次再迟到我就不等你了", [])


@pytest.mark.skipif(not LocalLLMTranslator(LocalCfg()).available()[0], reason="local model not downloaded")
def test_local_model_translates_and_stops_its_server():
    tr = LocalLLMTranslator(LocalCfg())
    tr.warmup()
    proc = tr._proc
    assert proc is not None and proc.poll() is None
    t = time.perf_counter()
    out = tr.translate("等一下，你刚才说什么？", [])
    assert time.perf_counter() - t < 3.0
    assert out and all(ord(ch) < 0x3000 for ch in out), out  # English, no Chinese left
    tr.close()
    assert proc.wait(5) is not None


HY_MT2 = "models/hy-mt2-1.8b/Hy-MT2-1.8B-Q4_K_M.gguf"
INDEX = "models/index-translate-2b/Index-Translate-2B.Q4_K_M.gguf"


def test_hy_mt_model_gets_its_own_prompt_and_no_context(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg(model=HY_MT2, use_context=True))
    body = tr.request_body("你好", retry_hint=False)
    assert body["messages"] == [{"role": "user", "content": "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n你好"}]
    assert body["temperature"] == 0 and body["repeat_penalty"] == 1.05
    retry = tr.request_body("你好", retry_hint=True)["messages"][0]["content"]
    assert retry.startswith("Translate the following segment into English") and retry.endswith("你好")
    seen = []
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: seen.append(user) or "Hello")
    assert tr.translate("你好", ["上一句"]) == "Hello"
    assert seen == ["你好"]  # previous lines are not sent: they made this model slower and less reliable


def test_qwen_model_keeps_its_system_prompt():
    body = LocalLLMTranslator(LocalCfg()).request_body("你好", retry_hint=False)
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1] == {"role": "user", "content": "你好"}
    assert "repeat_penalty" not in body


def test_local_drops_a_stray_chinese_character(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg())
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "Pour me, thank you喵")
    assert tr.translate("灌注我 谢谢喵", []) == "Pour me, thank you"
    assert tr.strip_stray_han("it’s the菌 station 9") == "it’s the station 9"
    assert LocalLLMTranslator(LocalCfg(), target="ja").strip_stray_han("博士、ありがとう") == "博士、ありがとう"


def test_local_model_names():
    from subtrans.translate.local import model_label

    assert model_label(HY_MT2) == "Hy-MT2 1.8B (better translations)"
    assert model_label(INDEX) == "Index-Translate 2B (best translations, slowest)"
    assert model_label("models/qwen2.5-1.5b-instruct/qwen2.5-1.5b-instruct-q4_k_m.gguf", detail=False) == "Qwen2.5 1.5B"
    assert model_label("models/other/some-model-q4_k_m.gguf") == "some-model-q4_k_m"


def test_index_translate_gets_its_prompt_with_thinking_off(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg(model=INDEX, use_context=True))
    body = tr.request_body("你好", retry_hint=False)
    assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"  # no system prompt
    msg = body["messages"][0]["content"]
    assert msg.startswith("请将以下视频字幕翻译成英语") and "【源文】\n你好\n" in msg and "文字识别" in msg
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["temperature"] == 0
    assert tr.request_body("你好", retry_hint=True)["messages"][0]["content"].startswith("请将以下文本翻译为英语")
    seen = []
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: seen.append(user) or "Hello")
    assert tr.translate("你好", ["上一句"]) == "Hello" and seen == ["你好"]  # the line alone


def test_local_clean_drops_thinking_and_keeps_inner_quotes():
    c = LocalLLMTranslator.clean
    assert c("<think>\n\n</think>\n\nDoctor, don't die!") == "Doctor, don't die!"
    assert c('In our Yan Kingdom, this is called "swearing brotherhood."') == \
        'In our Yan Kingdom, this is called "swearing brotherhood."'
    assert c('"Hello') == "Hello"


@pytest.mark.skipif(not LocalLLMTranslator(LocalCfg(model=INDEX)).available()[0], reason="Index-Translate not downloaded")
def test_index_translate_model_translates():
    tr = LocalLLMTranslator(LocalCfg(model=INDEX))
    tr.warmup()
    out = tr.translate("你好，有人吗？ 两份炒饭谢谢！", [])
    tr.close()
    assert "fried rice" in out.lower() and "think" not in out.lower(), out


@pytest.mark.skipif(not LocalLLMTranslator(LocalCfg(model=HY_MT2)).available()[0], reason="Hy-MT2 not downloaded")
def test_hy_mt_model_translates():
    tr = LocalLLMTranslator(LocalCfg(model=HY_MT2))
    tr.warmup()
    out = tr.translate("你好，有人吗？ 两份炒饭谢谢！", [])
    tr.close()
    assert "fried rice" in out.lower() and all(ord(ch) < 0x3000 for ch in out), out


def test_translation_benchmark_script_and_reference_set():
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("eval_translators", root / "scripts" / "eval_translators.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ref = "Hello, is anyone there? Two servings of fried rice, please!"
    assert ev.chrf(ref, [ref]) == 100.0 and ev.chrf("", [ref]) == 0.0
    near = ev.chrf("Hello, is anyone there? Two portions of fried rice, please!", [ref])
    wrong = ev.chrf("Hello, is anyone there? Thank you for the fried rice.", [ref])
    assert near > wrong > ev.chrf("The kitten actually prefers cigar tea.", [ref])
    assert ev.chrf("Where's the Doctor?", ["", "Where's the Doctor?"]) == 100.0  # the better reference counts
    refs = json.loads((root / "tests" / "data" / "translation_refs.json").read_text(encoding="utf-8"))
    assert len(refs) == 167 and [r["i"] for r in refs] == list(range(167))
    assert all(r["ocr"] and r["ref_en"] for r in refs)
    assert {r["kind"] for r in refs} <= {"clean", "misread", "garbled", "fragment", "sign"}


def test_two_captions_at_once_both_get_their_translation():
    tr = FakeTranslator({"上面": 0.3, "下面": 0.05, "新的": 0.05})
    svc, results, _ = make_service(tr)
    svc.submit("上面", slot=0)  # top caption
    svc.submit("下面", slot=1)  # bottom caption, on screen at the same time
    assert wait_for(lambda: {r[0] for r in results} == {"上面", "下面"})
    # a caption that went away: its late result isn't reported
    results.clear()
    svc.submit("新的", slot=2)
    tr.delays["慢慢"] = 0.3
    svc.submit("慢慢", slot=3)
    svc.withdraw(3)
    time.sleep(0.5)
    assert [r[0] for r in results] == ["新的"]
    svc.close()


def test_clearing_the_cache_empties_memory_and_file(tmp_path):
    import json

    from subtrans.translate.base import TranslationCache, TranslationService

    path = tmp_path / "translation_cache.json"
    cache = TranslationCache(path)
    cache.put("fake", "你好", "Hello")
    cache.put("fake", "再见", "Goodbye")
    cache.save()
    assert len(TranslationCache(path)) == 2  # saved
    svc = TranslationService(FakeTranslator(), cache, lambda *a: None)
    svc.context.append("你好")
    assert svc.clear_cache() == 2
    assert len(cache) == 0 and cache.get("fake", "你好") is None and not svc.context
    assert json.loads(path.read_text(encoding="utf-8")) == {}
    svc.close()  # nothing new to save: the file stays empty
    assert len(TranslationCache(path)) == 0


def test_settings_dialog_shows_the_cache_and_clears_it():
    from PySide6.QtWidgets import QApplication

    from subtrans.config import load_config
    from subtrans.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    lines = [3]
    dlg = SettingsDialog(load_config(use_state=False), ["1: 1920x1080"], None,
                         cache_lines=lambda: lines[0], clear_cache=lambda parent: lines.__setitem__(0, 0))
    assert dlg.cache_label.text() == "3 saved translations" and dlg.cache_btn.isEnabled()
    dlg._on_clear_cache()
    assert dlg.cache_label.text() == "0 saved translations" and not dlg.cache_btn.isEnabled()
    dlg.deleteLater()


def test_local_server_takes_one_line_at_a_time_on_the_gpu():
    from subtrans.config import LocalCfg
    from subtrans.translate.local import LocalLLMTranslator

    cpu = LocalLLMTranslator(LocalCfg(gpu_layers=0)).server_cmd(1234)
    gpu = LocalLLMTranslator(LocalCfg(gpu_layers=99)).server_cmd(1234)
    assert "--parallel" not in cpu and cpu[cpu.index("-ngl") + 1] == "0"
    assert gpu[gpu.index("--parallel") + 1] == "1" and gpu[gpu.index("-ngl") + 1] == "99"


def test_settings_dialog_gpu_checkbox_saves_gpu_layers_to_state():
    from PySide6.QtWidgets import QApplication

    from subtrans.config import load_config
    from subtrans.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    cfg = load_config(use_state=False)
    assert cfg.translate.local.gpu_layers == 0
    dlg = SettingsDialog(cfg, ["1: 1920x1080"], None)
    assert not dlg.local_gpu.isChecked()
    assert dlg.apply()["translator"] is False  # untouched: nothing saved
    assert "local" not in cfg._state.get("translate", {})
    dlg.local_gpu.setChecked(True)
    assert dlg.apply()["translator"] is True  # the app restarts the local model with it
    assert cfg.translate.local.gpu_layers == 99 and cfg._state["translate"]["local"]["gpu_layers"] == 99
    dlg.deleteLater()
    dlg = SettingsDialog(cfg, ["1: 1920x1080"], None)
    assert dlg.local_gpu.isChecked()
    dlg.local_gpu.setChecked(False)
    assert dlg.apply()["translator"] is True and cfg.translate.local.gpu_layers == 0
    dlg.deleteLater()


def test_settings_dialog_status_wraps_long_paths():
    from PySide6.QtWidgets import QApplication

    from subtrans.config import load_config
    from subtrans.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    dlg = SettingsDialog(load_config(use_state=False), ["1: 1920x1080"], None)
    assert dlg.backend_status.wordWrap()
    dlg.backend.setCurrentIndex(dlg.backend.findData("local"))
    dlg.cfg.translate.local.server_exe = "no\\such\\folder/llama-server.exe"
    dlg._update_status("local")
    text = dlg.backend_status.text()
    assert "llama-server.exe" in text and "such" in text
    assert all(text[i + 1] == "\u200b" for i, ch in enumerate(text) if ch in "\\/")  # a break after each
    dlg.deleteLater()


@pytest.mark.skipif(not LocalLLMTranslator(LocalCfg()).available()[0], reason="local model not downloaded")
def test_gpu_warm_up_processes_every_small_piece_size_exactly():
    """llama.cpp's Vulkan build compiles GPU code per size of work; the warm-up must hit each size,
    not have most of it reused from earlier prompts (the server remembers older prompts too)."""
    tr = LocalLLMTranslator(LocalCfg(gpu_layers=99))  # without a usable GPU llama.cpp runs it on the CPU
    try:
        tr._ensure_server()
        tr._chat("你好", retry_hint=False)
        assert tr.warm_gpu() == list(LocalLLMTranslator.GPU_WARM_SIZES)
        assert set(range(1, 9)) <= set(LocalLLMTranslator.GPU_WARM_SIZES)
        out = tr.translate("等一下，你刚才说什么？", [])  # still translates after it
        assert out and all(ord(ch) < 0x3000 for ch in out), out
    finally:
        tr.close()


def test_the_cpu_skips_the_gpu_warm_up(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg(gpu_layers=0))
    monkeypatch.setattr(tr, "available", lambda: (True, ""))
    monkeypatch.setattr(tr, "_ensure_server", lambda: 1234)
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: "Hello")
    monkeypatch.setattr(tr, "warm_gpu", lambda: pytest.fail("the GPU warm-up ran on the CPU"))
    tr.warmup()


# ------------------------------------------------------------------ 1.9.0
class ScriptedTranslator(Translator):
    """Replies with its name, or fails as told; ``hold`` keeps every line waiting until it is set."""

    def __init__(self, name="fake", fail=None, hold=None):
        self.name, self.fail, self.hold = name, fail, hold
        self.contexts: dict[str, list[str]] = {}

    def translate(self, text, context):
        self.contexts[text] = list(context)
        if self.hold is not None:
            self.hold.wait(3)
        if self.fail is not None:
            raise self.fail
        return f"{self.name}({text})"


def test_switching_translator_translates_the_caption_on_screen_again():
    """Switching translator while a line was up showed 'translation failed' until the next subtitle:
    the old translator was closed under its request, and nobody asked the new one."""
    hold = threading.Event()
    svc, results, _ = make_service(ScriptedTranslator("old", fail=ConnectionResetError("closed"), hold=hold))
    svc.submit("你好", 0)
    svc.set_translator(ScriptedTranslator("new"))
    assert wait_for(lambda: results)
    hold.set()  # the old request fails now: not shown, the new translator has answered
    time.sleep(0.2)
    assert [r[:3] for r in results] == [("你好", "new(你好)", None)]
    # a line that failed before the switch (no API key, say) is asked again too
    svc.set_translator(ScriptedTranslator("broken", fail=TranslationError("no key")))
    svc.submit("再见", 0)
    assert wait_for(lambda: len(results) == 2) and results[1][2]
    svc.set_translator(ScriptedTranslator("fixed"))
    assert wait_for(lambda: len(results) == 3) and results[2][:3] == ("再见", "fixed(再见)", None)
    svc.close()


def test_a_line_submitted_while_the_last_one_translates_gets_it_as_context():
    """Context lines were remembered when a translation finished, so with Claude or DeepSeek
    taking a second or two, the next line was often sent without the one before it."""
    hold = threading.Event()
    tr = ScriptedTranslator(hold=hold)
    svc, results, _ = make_service(tr)
    svc.submit("第一句", 0)
    svc.submit("第二句", 0)
    assert wait_for(lambda: "第二句" in tr.contexts)
    assert tr.contexts["第二句"] == ["第一句"]
    hold.set()
    svc.close()


def test_translation_cache_is_saved_whole_and_retried_after_a_failed_save(tmp_path, monkeypatch):
    """The cache file was truncated and rewritten in place: a crash mid-save lost every line."""
    import json

    import subtrans.translate.base as base

    path = tmp_path / "translation_cache.json"
    cache = TranslationCache(path)
    cache.put("fake", "你好", "Hello")

    def in_use(p, text):
        raise PermissionError("in use by another program")

    monkeypatch.setattr(base, "write_atomic", in_use)
    cache.save()  # failed: still waiting to be saved
    monkeypatch.undo()
    cache.save()
    assert json.loads(path.read_text(encoding="utf-8")) == {"fake|你好": "Hello"}
    assert [p.name for p in tmp_path.iterdir()] == ["translation_cache.json"]  # no temporary file left


def test_requests_to_the_local_model_skip_any_proxy():
    from subtrans.translate.backends import http_session

    assert http_session(local=True).trust_env is False
    assert http_session().trust_env is True  # online translators still use the system proxy


def test_settings_dialog_keeps_the_monitor_of_an_unplugged_screen():
    """Monitor 2 unplugged: the dialog shows monitor 1, and OK for an unrelated change saved
    monitor 1 for good."""
    from PySide6.QtWidgets import QApplication

    from subtrans.config import load_config
    from subtrans.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    cfg = load_config(use_state=False)
    cfg.capture.monitor = 2
    dlg = SettingsDialog(cfg, ["1: 1920x1080"], None, cache_lines=lambda: 0, clear_cache=lambda parent: None)
    dlg.apply()
    assert cfg.capture.monitor == 2
    dlg.deleteLater()
    cfg.capture.monitor = 1
    dlg = SettingsDialog(cfg, ["1: 1920x1080", "2: 2560x1440"], None, cache_lines=lambda: 0,
                         clear_cache=lambda parent: None)
    dlg.monitor.setCurrentIndex(1)
    assert dlg.apply()["capture"] and cfg.capture.monitor == 2  # picked in the dialog: saved
    dlg.deleteLater()


def test_overlay_saved_off_every_screen_goes_back_to_the_default_place():
    """A position saved at another display scaling, or on a display that's gone, put the overlay
    where nobody could see it."""
    from PySide6.QtWidgets import QApplication

    from subtrans.config import load_config
    from subtrans.ui.overlay import SubtitleOverlay

    app = QApplication.instance() or QApplication([])  # noqa: F841
    cfg = load_config(use_state=False).overlay
    cfg.position = None
    ov = SubtitleOverlay(cfg, 1)
    default = ov._anchor()
    cfg.position = [default[0], default[1] + 20000]  # below every screen
    assert ov._anchor() == default
    cfg.position = [default[0] - 50, default[1] - 100]  # on a screen: kept
    assert ov._anchor() == (default[0] - 50, default[1] - 100)
    ov.deleteLater()
