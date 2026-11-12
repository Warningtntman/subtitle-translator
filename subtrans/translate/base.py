"""Translator interface, cache, and the background 'latest wins' translation service."""
from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from pathlib import Path
from typing import Callable

from ..dedupe import normalize

log = logging.getLogger(__name__)

LANG_NAMES = {
    "en": "English", "ja": "Japanese", "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "vi": "Vietnamese", "th": "Thai", "id": "Indonesian",
    "ar": "Arabic", "zh-TW": "Traditional Chinese", "nl": "Dutch", "pl": "Polish", "tr": "Turkish",
}

LLM_SYSTEM_PROMPT = (
    "You translate burnt-in Chinese subtitles from videos into natural, concise {lang}. "
    "The Chinese comes from OCR and may contain recognition errors, missing punctuation or stray "
    "characters; infer the intended line. Reply with only the translation of the line marked CURRENT: "
    "no quotes, notes, pinyin or explanations."
)


def llm_user_prompt(text: str, context: list[str]) -> str:
    parts = []
    if context:
        parts.append("Previous subtitle lines (context only, do not translate):")
        parts.extend(f"- {c}" for c in context)
        parts.append("")
    parts.append(f"CURRENT: {text}")
    return "\n".join(parts)


class TranslationError(Exception):
    pass


class Translator(ABC):
    name = "base"

    @property
    def cache_tag(self) -> str:
        """Part of the cache key, e.g. backend + model + target language."""
        return self.name

    @abstractmethod
    def translate(self, text: str, context: list[str]) -> str: ...

    def translate_tagged(self, text: str, context: list[str]) -> tuple[str, str]:
        """The translation and the cache tag of whoever produced it: a backend that falls back
        to another service caches that answer under the other service's name."""
        return self.translate(text, context), self.cache_tag

    def lookup_tags(self) -> list[str]:
        """Cache tags a line is looked up under, best first."""
        return [self.cache_tag]

    def available(self) -> tuple[bool, str]:
        """(ok, reason) - e.g. (False, 'DEEPL_AUTH_KEY not set')."""
        return True, ""

    def warmup(self) -> None:
        """Get ready ahead of the first line (e.g. start a local model server). Runs off the UI thread."""

    def close(self) -> None:
        """Release resources (e.g. stop a local model server)."""


class NoopTranslator(Translator):
    """Shows the recognised Chinese as-is (OCR-only mode)."""

    name = "none"

    def translate(self, text: str, context: list[str]) -> str:
        return text


class TranslationCache:
    def __init__(self, path: Path | None, max_size: int = 5000) -> None:
        self.path = path
        self.max_size = max_size
        self._d: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._dirty = False
        if path and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError(f"expected an object, got {type(data).__name__}")
                self._d.update((str(k), v) for k, v in data.items() if isinstance(v, str))
            except (OSError, ValueError, TypeError) as e:
                log.warning("ignoring unreadable translation cache %s: %s", path, e)

    @staticmethod
    def key(tag: str, text: str) -> str:
        return f"{tag}|{normalize(text)}"

    def __len__(self) -> int:
        return len(self._d)

    def clear(self) -> int:
        """Forget every cached translation, in memory and in the file. Returns how many."""
        with self._lock:
            n = len(self._d)
            self._d.clear()
            self._dirty = False
        if self.path:
            try:
                self.path.write_text("{}", encoding="utf-8")
            except OSError as e:
                log.warning("could not clear translation cache file: %s", e)
        return n

    def get(self, tag: str, text: str) -> str | None:
        k = self.key(tag, text)
        with self._lock:
            v = self._d.get(k)
            if v is not None:
                self._d.move_to_end(k)
            return v

    def put(self, tag: str, text: str, value: str) -> None:
        with self._lock:
            self._d[self.key(tag, text)] = value
            self._d.move_to_end(self.key(tag, text))
            while len(self._d) > self.max_size:
                self._d.popitem(last=False)
            self._dirty = True

    def save(self) -> None:
        if not self.path or not self._dirty:
            return
        with self._lock:
            data = dict(self._d)
            self._dirty = False
        try:
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
        except OSError as e:
            log.warning("could not save translation cache: %s", e)


ResultCallback = Callable[[str, str, "str | None"], None]  # (source, translation, error)


class TranslationService:
    """Runs translations on a small thread pool.

    * ``submit(text, slot)``: the subtitle that should be shown now in caption slot ``slot``
      (several captions can be on screen at once). Its result is reported through ``on_result``;
      results for lines that slot no longer shows are cached but not reported.
    * ``withdraw(slot)``: that caption is gone; drop its pending result.
    * ``prefetch(text)``: a line that will probably become the subtitle (seen once, waiting for
      confirmation). It is translated in the background and cached, so the later ``submit`` is
      instant. If it is still running when ``submit`` comes, ``submit`` simply waits for it.
    Several requests can run at once, so a slow reply never holds up the next line.
    """

    def __init__(self, translator: Translator, cache: TranslationCache, on_result: ResultCallback,
                 context_lines: int = 3, max_workers: int = 3) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.translator = translator
        self.cache = cache
        self.on_result = on_result
        self.context: deque[str] = deque(maxlen=max(0, context_lines))
        self.max_workers = max_workers
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="translate")
        self._lock = threading.Lock()
        self._inflight: set[str] = set()
        self._wanted: dict[int, str] = {}  # caption slot -> cache key of the line wanted there
        self._closed = False
        self._warm(translator)

    def _warm(self, translator: Translator) -> None:
        def run() -> None:
            try:
                translator.warmup()
            except Exception as e:  # noqa: BLE001 - reported again on first use
                log.warning("%s: warm-up failed: %s", translator.name, e)

        threading.Thread(target=run, name=f"warmup-{translator.name}", daemon=True).start()

    def set_translator(self, translator: Translator) -> None:
        with self._lock:
            old, self.translator = self.translator, translator
        if old is not translator:
            threading.Thread(target=old.close, name="close-translator", daemon=True).start()
        self._warm(translator)

    def submit(self, text: str, slot: int = 0) -> None:
        tr = self.translator
        key = self.cache.key(tr.cache_tag, text)
        with self._lock:
            self._wanted[slot] = key
        cached = self._cached(tr, text)
        if cached is not None:
            self._remember(text)
            self.on_result(text, cached, None)
            return
        self._start(tr, text, key, required=True)

    def withdraw(self, slot: int) -> None:
        with self._lock:
            self._wanted.pop(slot, None)

    def _cached(self, tr: Translator, text: str) -> str | None:
        for tag in tr.lookup_tags():
            hit = self.cache.get(tag, text)
            if hit is not None:
                return hit
        return None

    def prefetch(self, text: str) -> None:
        tr = self.translator
        if self._cached(tr, text) is not None:
            return
        self._start(tr, text, self.cache.key(tr.cache_tag, text), required=False)

    def _start(self, tr: Translator, text: str, key: str, required: bool) -> None:
        with self._lock:
            if self._closed or key in self._inflight:
                return  # already on its way; the running job reports it if it's wanted by then
            if not required and len(self._inflight) >= self.max_workers:
                return  # don't let guesses crowd out the real subtitle
            self._inflight.add(key)
            ctx = list(self.context)
        self._pool.submit(self._job, tr, text, key, ctx)

    def _remember(self, text: str) -> None:
        with self._lock:
            if self.context.maxlen and (not self.context or self.context[-1] != text):
                self.context.append(text)

    def _job(self, tr: Translator, text: str, key: str, ctx: list[str]) -> None:
        t0 = time.perf_counter()
        out, err = "", None
        try:
            out, tag = tr.translate_tagged(text, ctx)
            out = out.strip()
            self.cache.put(tag, text, out)
            log.info("[%s %.2fs] %s -> %s", tr.name, time.perf_counter() - t0, text, out)
        except Exception as e:  # noqa: BLE001 - any backend failure is reported, never fatal
            err = f"{type(e).__name__}: {e}"
            log.warning("translation failed (%s): %s", tr.name, e)
        with self._lock:
            self._inflight.discard(key)
            wanted = key in self._wanted.values() and not self._closed
        if wanted:
            if not err:
                self._remember(text)
            self.on_result(text, out, err)

    def clear_cache(self) -> int:
        """Drop all cached translations (and the lines kept as context for LLM translators)."""
        with self._lock:
            self.context.clear()
        n = self.cache.clear()
        log.info("translation cache cleared (%d lines)", n)
        return n

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.cache.save()
        try:
            self.translator.close()
        except Exception as e:  # noqa: BLE001
            log.warning("closing translator failed: %s", e)
