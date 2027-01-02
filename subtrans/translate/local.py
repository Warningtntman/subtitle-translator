"""Offline translation: a small LLM served by llama.cpp's llama-server. Three models are supported,
each with its own prompt format: Qwen2.5-1.5B-Instruct (fastest), Tencent's Hy-MT2-1.8B translation
model (better translations) and Bilibili's Index-Translate-2B (best translations, slowest). All are
GGUF files under models/; any other GGUF chat model gets Qwen's prompt.

The server is started on demand as a hidden child process on a free localhost port and is tied
to this process with a Windows job object, so it can't outlive the app even if the app is killed.
Measured on a Ryzen AI 5 340 while OCR runs: ~0.5 s per line for Qwen, ~0.63 s for Hy-MT2 and
~1.3 s for Index-Translate (see README).
"""
from __future__ import annotations

import ctypes
import logging
import re
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

from .. import win32
from ..config import ROOT, LocalCfg
from ..dedupe import cjk_ratio, normalize
from ..ocrfix import clean_ocr, interjection_translation
from .base import LANG_NAMES, TranslationError, Translator, llm_user_prompt
from .backends import http_session

log = logging.getLogger(__name__)

# Short, single-line prompt: in testing this was faster and more reliable for a 1.5B model than
# the longer prompt the cloud LLMs get.
SYSTEM = ("Translate the Chinese video subtitle into natural, concise {lang}. It comes from OCR and may "
          "contain recognition errors; infer the intended line. Reply with only the {lang} translation, "
          "no quotes or notes.")
_QUOTES = "\"“”「」『』"
_SINGLE_QUOTES = "'‘’"  # these are apostrophes too

# Hy-MT (Tencent's translation models) has no system prompt: it gets the instruction it was trained
# on, in Chinese, naming the target language in Chinese. Previous lines as context made it slower
# and it sometimes translated them too, so it always gets the line alone.
HY_PROMPT = "将以下文本翻译为{lang}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
HY_PROMPT_EN = "Translate the following segment into {lang}, without additional explanation.\n\n{text}"
ZH_LANG_NAMES = {
    "en": "英语", "ja": "日语", "ko": "韩语", "fr": "法语", "de": "德语", "es": "西班牙语", "it": "意大利语",
    "pt": "葡萄牙语", "ru": "俄语", "vi": "越南语", "th": "泰语", "id": "印尼语", "ar": "阿拉伯语",
    "zh-TW": "繁体中文", "nl": "荷兰语", "pl": "波兰语", "tr": "土耳其语",
}
_HAN_TARGETS = {"ja", "zh-TW"}  # target languages written with Chinese characters

# Index-Translate (Bilibili, built on Qwen3.5): its "instTrans" format, which takes requirements, told
# that the text is OCR'd video subtitles. In testing that read misrecognised lines a little better
# than its plain prompt, at the same speed. Its thinking mode is switched off per request.
INDEX_PROMPT = ("请将以下视频字幕翻译成{lang}，并且严格遵循所有约束要求。\n\n【源文】\n{text}\n\n【约束要求】\n"
                "1. 【注意】源文是视频画面中字幕的文字识别结果，可能有错别字或漏字，请按原意翻译，口语化、简洁\n\n"
                "只输出译文，不要有任何额外说明。")
INDEX_PROMPT_PLAIN = "请将以下文本翻译为{lang}，直接输出翻译结果，不要进行任何解释。\n\n{text}"
_HAN_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff]+")

# (part of the file name, name to show, what it's good at)
KNOWN_MODELS = [
    ("index-translate", "Index-Translate 2B", "best translations, slowest"),
    ("hy-mt2", "Hy-MT2 1.8B", "better translations"),
    ("hy-mt1.5", "HY-MT1.5 1.8B", "translation model"),
    ("qwen2.5-1.5b", "Qwen2.5 1.5B", "fastest"),
]


def model_family(model: str | Path) -> str:
    """Which prompt format a model file gets: "index", "hy-mt" or "qwen" (any other chat model)."""
    name = Path(model).name.lower()
    if "index-translate" in name:
        return "index"
    if "hy-mt" in name:
        return "hy-mt"
    return "qwen"


def is_hy_mt(model: str | Path) -> bool:
    """A Tencent Hy-MT translation model (by its file name)."""
    return model_family(model) == "hy-mt"


def model_label(model: str | Path, detail: bool = True) -> str:
    """Name to show for a model file: "Hy-MT2 1.8B (better translations)", or the file name."""
    name = Path(model).name.lower()
    for key, label, note in KNOWN_MODELS:
        if key in name:
            return f"{label} ({note})" if detail else label
    return Path(model).stem


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _KillOnCloseJob:
    """Windows job object: every process assigned to it dies when our process exits."""

    def __init__(self) -> None:
        self.handle = None
        if sys.platform != "win32":
            return

        class IO_COUNTERS(ctypes.Structure):  # noqa: N801
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                        "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.handle = job
            self._k32 = k32

    def assign(self, proc: subprocess.Popen) -> None:
        if self.handle is not None:
            if not self._k32.AssignProcessToJobObject(self.handle, int(proc._handle)):  # noqa: SLF001
                log.warning("could not tie llama-server to this process (error %d)", ctypes.get_last_error())


_JOB: _KillOnCloseJob | None = None


_PAIRS = {"“": "”", "「": "」", "『": "』"}


def _wrapped(s: str, quotes: str) -> bool:
    """One pair of these quotes is around the whole line. In '"Yes" and "no"' and 「はい」と「いいえ」 the
    first one is closed again inside the line."""
    if len(s) < 2 or s[0] not in quotes or s[-1] not in quotes:
        return False
    if s[-1] == _PAIRS.get(s[0]):
        depth = 0
        for i, ch in enumerate(s):
            depth += (ch == s[0]) - (ch == s[-1])
            if depth <= 0:
                return i == len(s) - 1
        return True
    # Opening and closing quotes look alike: one that follows a space opens, any other closes. Closed
    # and then opened again, the outer two aren't a pair. (Closed only: the end of "goin'".)
    inner, depth, closed = s[1:-1], 0, False
    for i, ch in enumerate(inner):
        if ch not in quotes or (inner[:i][-1:].isalnum() and inner[i + 1:][:1].isalnum()):  # "it's"
            continue
        if i == 0 or inner[i - 1].isspace():
            if closed:
                return False
            depth += 1
        elif depth:
            depth -= 1
        else:
            closed = True
    return True


def _is_traditional(s: str) -> bool:
    """Every Chinese character in it is used in Traditional Chinese."""
    han = "".join(_HAN_RE.findall(s)).replace("台", "")  # 台灣 is written with it as often as 臺灣
    # 么 is only the simplified 麼, but Windows leaves it alone. Big5 alone doesn't tell: it has 听 and 体.
    return "么" not in han and win32.to_traditional(han) == han


class LocalLLMTranslator(Translator):
    name = "local"

    def __init__(self, cfg: LocalCfg, target: str = "en") -> None:
        self.cfg = cfg
        self.target = target
        self.lang = LANG_NAMES.get(target, target)
        self.exe = _resolve(cfg.server_exe)
        self.model = _resolve(cfg.model)
        self.family = model_family(self.model)
        self._proc: subprocess.Popen | None = None
        self._port = 0
        self._lock = threading.Lock()
        self._log_tail: list[str] = []
        self._closed = False  # replaced by another translator: never start the server again

    @property
    def cache_tag(self) -> str:
        return f"local:{self.model.stem}:{self.lang}:f2"  # f2: which OCR clean-up it got

    def available(self) -> tuple[bool, str]:
        if not self.exe.exists():
            return False, f"run scripts\\get_local_model.py first (llama-server not found at {self.exe})"
        if not self.model.exists():
            return False, f"run scripts\\get_local_model.py first (model not found at {self.model})"
        return True, f"offline: {self.model.name}"

    # ------------------------------------------------------------- server
    def warmup(self) -> None:
        ok, why = self.available()
        if ok:
            self._ensure_server()
            self._chat("你好", retry_hint=False)  # first request is slower; pay for it now
            if self.cfg.gpu_layers > 0:
                try:
                    t0 = time.monotonic()
                    self.warm_gpu()
                    log.info("GPU warm-up done in %.1fs", time.monotonic() - t0)
                except Exception as e:  # noqa: BLE001 - lines still translate, a first one may stall
                    log.warning("GPU warm-up incomplete: %s", e)

    # Sizes (in tokens) of the piece of a prompt the model processes at once that warm_gpu() covers.
    GPU_WARM_SIZES = (*range(1, 9), 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)

    def warm_gpu(self) -> list[int]:
        """llama.cpp's Vulkan backend builds GPU code for each size of work the first time it meets
        it, which can hold a line up for seconds (NVIDIA's driver then keeps it on disk until the next
        driver update). After the first line, the unchanged start of the prompt is reused and only the
        rest is processed: 5-28 tokens for Qwen's test captions where the warm-up line was 52, and
        1-8 tokens for half of Hy-MT2's, where it was 21. So process pieces of every size up to 8 tokens,
        each of which gets its own GPU code, and a spread above that, now instead of mid-video.
        Nothing is reused from earlier prompts here (the server also remembers older ones), so exactly
        that many tokens are processed. Returns the sizes the server reports it processed."""
        port = self._ensure_server()
        sess = http_session(local=True)
        base = f"http://127.0.0.1:{port}"
        tokens = sess.post(f"{base}/tokenize", json={"content": "我们明天早上八点在学校门口见面吧。" * 40},
                           timeout=10).json()["tokens"]
        done = []
        for n in self.GPU_WARM_SIZES:
            r = sess.post(f"{base}/completion", json={"prompt": tokens[:n], "n_predict": 1, "cache_prompt": False},
                          timeout=self.cfg.start_timeout_s)
            r.raise_for_status()
            done.append(r.json().get("timings", {}).get("prompt_n", -1))
        return done

    def _ensure_server(self) -> int:
        with self._lock:
            if self._closed:
                raise TranslationError("this local model was closed (another translator was chosen)")
            if self._proc is not None and self._proc.poll() is None:
                return self._port
            ok, why = self.available()
            if not ok:
                raise TranslationError(why)
            global _JOB
            if _JOB is None:
                _JOB = _KillOnCloseJob()
            port = _free_port()
            c = self.cfg
            cmd = self.server_cmd(port)
            t0 = time.monotonic()
            flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                          encoding="utf-8", errors="replace", creationflags=flags,
                                          cwd=str(self.exe.parent))
            _JOB.assign(self._proc)
            threading.Thread(target=self._drain, args=(self._proc,), daemon=True).start()
            sess = http_session(local=True)
            while time.monotonic() - t0 < c.start_timeout_s:
                if self._closed:
                    self._stop_locked()
                    raise TranslationError("this local model was closed while it was starting")
                if self._proc.poll() is not None:
                    tail = "".join(self._log_tail[-8:]).strip()
                    self._proc = None
                    raise TranslationError(f"llama-server exited during start-up: {tail[-400:]}")
                try:
                    if sess.get(f"http://127.0.0.1:{port}/health", timeout=(0.2, 1)).status_code == 200:
                        self._port = port
                        log.info("local model ready in %.1fs (%s, %s, port %d)", time.monotonic() - t0,
                                 self.model.name, f"GPU, {c.gpu_layers} layers" if c.gpu_layers > 0
                                 else f"CPU, {c.threads} threads", port)
                        return port
                except Exception:  # noqa: BLE001 - not listening yet
                    pass
                time.sleep(0.2)
            self._stop_locked()
            raise TranslationError(f"llama-server did not start within {c.start_timeout_s:.0f}s")

    def server_cmd(self, port: int) -> list[str]:
        c = self.cfg
        cmd = [str(self.exe), "-m", str(self.model), "--host", "127.0.0.1", "--port", str(port),
               "-c", str(c.context_size), "-ngl", str(c.gpu_layers), "--threads", str(c.threads),
               "--no-webui", "--log-disable"]
        if c.gpu_layers > 0:
            # One line at a time on the GPU (a line takes about 0.1 s there). Lines sent together are
            # batched, and llama.cpp's Vulkan backend compiles GPU code for each batch size the first
            # time it is needed: Index-Translate stalled 11-14 s the first time 3 lines came at once,
            # 8 s for 4. One at a time only ever needs the code the warm-up request already compiled.
            cmd += ["--parallel", "1"]
        else:
            # Without this the Vulkan build keeps the model in memory shared with the graphics card, and
            # so not in the layout that llama.cpp's fastest CPU code needs. On a Ryzen AI 5 340 a line took
            # 0.02 (Qwen), 0.07 (Hy-MT2) and 0.14 s (Index-Translate) longer.
            cmd += ["--device", "none"]
        return cmd

    def _drain(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:  # keep the pipe from filling up; remember the end for error messages
            self._log_tail.append(line)
            del self._log_tail[:-40]

    def close(self) -> None:
        self._closed = True  # before the lock: a start-up holds it, and gives up when it sees this
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.info("local model stopped")

    # ---------------------------------------------------------- translate
    def request_body(self, user: str, retry_hint: bool) -> dict:
        """The chat request for this model. ``retry_hint``: the first reply came back in Chinese."""
        if self.family == "index":
            lang = ZH_LANG_NAMES.get(self.target, self.lang)  # its prompts name the target in Chinese
            content = (INDEX_PROMPT_PLAIN if retry_hint else INDEX_PROMPT).format(lang=lang, text=user)
            body = {"messages": [{"role": "user", "content": content}],
                    "chat_template_kwargs": {"enable_thinking": False}}
        elif self.family == "hy-mt":
            zh = ZH_LANG_NAMES.get(self.target)
            if retry_hint or not zh:
                content = HY_PROMPT_EN.format(lang=self.lang, text=user)
            else:
                content = HY_PROMPT.format(lang=zh, text=user)
            # Tencent's recommended repetition penalty; greedy decoding, so a line always reads the same
            body = {"messages": [{"role": "user", "content": content}], "repeat_penalty": 1.05}
        else:
            if retry_hint:
                user = f"Translate into {self.lang}: {user}"
            body = {"messages": [{"role": "system", "content": SYSTEM.format(lang=self.lang)},
                                 {"role": "user", "content": user}]}
        body.update({"temperature": 0, "max_tokens": self.cfg.max_tokens, "cache_prompt": True})
        return body

    def _chat(self, user: str, retry_hint: bool) -> str:
        port = self._ensure_server()
        r = http_session(local=True).post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                json=self.request_body(user, retry_hint), timeout=self.cfg.request_timeout_s)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""

    @staticmethod
    def clean(out: str) -> str:
        if "</think>" in out:  # a thinking block, in case the template's switch didn't take
            out = out.split("</think>", 1)[1]
        out = out.replace("<think>", "")
        out = out.strip().splitlines()[0].strip() if out.strip() else ""
        out = re.sub(r"^(translation|english)\s*:\s*", "", out, flags=re.I).strip()
        # Quotes around the whole line go; a quote inside it stays ('called "swearing brotherhood."',
        # '"Yes" and "no"')
        if any(_wrapped(out, q) for q in (_QUOTES, _SINGLE_QUOTES)):
            out = out[1:-1].strip()
        elif sum(out.count(q) for q in _QUOTES) == 1:
            out = out.strip(_QUOTES).strip()
        return out[:1].upper() + out[1:]  # the model sometimes starts with a lowercase letter

    def strip_stray_han(self, out: str) -> str:
        """Drop a Chinese character left in an otherwise translated line ("Thank you,喵")."""
        if self.target in _HAN_TARGETS or not _HAN_RE.search(out):
            return out
        s = _HAN_RE.sub(" ", out)
        s = re.sub(r"\s+([,.!?;:])", r"\1", s)
        s = re.sub(r"\s{2,}", " ", s).strip(" ,;:")
        return s or out

    def translate(self, text: str, context: list[str]) -> str:
        text = clean_ocr(text)  # a dash read as 一, 呜 read as 鸣, a doubled stutter syllable
        if self.target == "en":
            quick = interjection_translation(text)  # "嗯……", "呜呜呜": no model needed
            if quick:
                return quick
        # only Qwen takes previous lines: the translation models got slower and less reliable with them
        use_context = self.cfg.use_context and context and self.family == "qwen"
        user = llm_user_prompt(text, context) if use_context else text
        out = self.clean(self._chat(user, retry_hint=False))
        if self._untranslated(out, text):  # small models occasionally echo the Chinese back
            out = self.clean(self._chat(text, retry_hint=True))
        if self._untranslated(out, text):
            raise TranslationError("local model returned no translation")
        return self.strip_stray_han(out)

    def _untranslated(self, out: str, text: str) -> bool:
        """Empty, or the Chinese came back instead of a translation. Japanese and Traditional
        Chinese are written with Chinese characters, so for them only an echo of the line counts,
        and in Traditional Chinese a line like 你好 stays as it is."""
        if not out:
            return True
        if self.target in _HAN_TARGETS:
            same = normalize(out) == normalize(text)
            return same and not (self.target == "zh-TW" and _is_traditional(out))
        return cjk_ratio(out) > 0.3


def find_models(models_dir: Path | None = None) -> list[str]:
    """GGUF files under models/, as paths relative to the project (for the model dropdown)."""
    d = models_dir or ROOT / "models"
    if not d.exists():
        return []
    out = []
    for p in sorted(d.rglob("*.gguf")):
        try:
            out.append(p.relative_to(ROOT).as_posix())
        except ValueError:
            out.append(str(p))
    return out


__all__ = ["LocalLLMTranslator", "find_models", "is_hy_mt", "model_family", "model_label"]
