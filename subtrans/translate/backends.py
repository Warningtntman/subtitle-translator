"""Concrete translators: Google (free, default), MyMemory (free), DeepL, Claude, DeepSeek."""
from __future__ import annotations

import html
import logging
import os
import re
import threading
import time
from pathlib import Path

from ..config import ClaudeCfg, DeepSeekCfg
from .base import LANG_NAMES, LLM_SYSTEM_PROMPT, TranslationError, Translator, llm_user_prompt

log = logging.getLogger(__name__)

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) subtitle-translator"
_local = threading.local()

NO_KEY = "{0} not set. Set it as an environment variable, then restart the app"


def http_session(local: bool = False):
    """One kept-alive requests.Session per thread. Reusing the connection skips a TCP + TLS
    handshake per subtitle line (measured: ~1.7 s -> ~0.6-1.1 s for MyMemory).
    ``local``: for the model server on 127.0.0.1, which never goes through a proxy set in Windows
    or the environment (a VPN's proxy that doesn't exempt 127.* would get every request)."""
    import requests

    name = "local_session" if local else "session"
    s = getattr(_local, name, None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = _UA
        s.trust_env = not local
        setattr(_local, name, s)
    return s


def mymemory_target(code: str) -> str:
    return {"en": "en-US", "pt": "pt-BR", "zh-TW": "zh-TW"}.get(code, code)


class MyMemoryTranslator(Translator):
    """Free MyMemory API (translated.net). No key; ~5000 chars/day anonymously."""

    name = "mymemory"
    URL = "https://api.mymemory.translated.net/get"

    def __init__(self, source: str = "zh-CN", target: str = "en", timeout: float = 8.0) -> None:
        self.source = source
        self.target = target
        self.timeout = timeout

    @property
    def cache_tag(self) -> str:
        return f"mymemory:{self.target}"

    def translate(self, text: str, context: list[str]) -> str:
        r = http_session().get(self.URL, params={"q": text, "langpair": f"{self.source}|{mymemory_target(self.target)}"},
                               timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        out = html.unescape((data.get("responseData") or {}).get("translatedText") or "").strip()
        if str(data.get("responseStatus")) != "200" or not out:
            raise TranslationError(out or f"MyMemory status {data.get('responseStatus')}")
        if "MYMEMORY WARNING" in out.upper():
            raise TranslationError("MyMemory free daily quota used up")
        return out


class GoogleTranslator(Translator):
    """Free Google Translate web endpoint (the one deep-translator uses). No key, but unofficial:
    Google sometimes answers a network with a 'sorry/CAPTCHA' page. We detect that from the
    redirect without following it (~0.3 s) and use MyMemory for a while instead."""

    name = "google"
    URL = "https://translate.google.com/m"
    COOLDOWN_S = 600.0
    MAX_COOLDOWN_S = 3600.0
    _RESULT = re.compile(r'<div[^>]*class="result-container"[^>]*>(.*?)</div>', re.S)
    _TAG = re.compile(r"<[^>]+>")

    def __init__(self, source: str = "zh-CN", target: str = "en", timeout: float = 6.0) -> None:
        self.source = source
        self.target = target
        self.timeout = timeout
        self._fallback = MyMemoryTranslator(source, target)
        self._blocked_until = 0.0
        self._cooldown = self.COOLDOWN_S
        self._lock = threading.Lock()

    @property
    def cache_tag(self) -> str:
        return f"google:{self.target}"

    def _google(self, text: str) -> str | None:
        r = http_session().get(self.URL, params={"sl": self.source, "tl": self.target, "q": text},
                               allow_redirects=False, timeout=self.timeout)
        if r.status_code in (301, 302, 403, 429):
            with self._lock:
                if time.monotonic() < self._blocked_until:
                    return None  # lines asked at the same time: one refusal, not one each
                self._blocked_until = time.monotonic() + self._cooldown
                log.warning("Google Translate is refusing this network (HTTP %d); using MyMemory for %d min",
                            r.status_code, self._cooldown // 60)
                self._cooldown = min(self._cooldown * 2, self.MAX_COOLDOWN_S)
            return None
        r.raise_for_status()
        m = self._RESULT.search(r.text)
        if not m:
            log.warning("Google Translate answered in an unexpected format; using MyMemory for this line")
            return None
        with self._lock:
            self._cooldown = self.COOLDOWN_S
        return html.unescape(self._TAG.sub("", m.group(1))).strip() or None

    def translate(self, text: str, context: list[str]) -> str:
        return self.translate_tagged(text, context)[0]

    def translate_tagged(self, text: str, context: list[str]) -> tuple[str, str]:
        if time.monotonic() >= self._blocked_until:
            try:
                out = self._google(text)
                if out:
                    return out, self.cache_tag
            except Exception as e:  # noqa: BLE001 - network hiccup: fall through to MyMemory
                log.warning("Google Translate request failed (%s); using MyMemory for this line", e)
        # cached as MyMemory's, so it isn't served as Google's once Google answers again
        return self._fallback.translate(text, context), self._fallback.cache_tag

    def lookup_tags(self) -> list[str]:
        tags = [self.cache_tag]
        if time.monotonic() < self._blocked_until:  # while Google refuses, MyMemory's answers will do
            tags.append(self._fallback.cache_tag)
        return tags


def deepl_target(code: str) -> str:
    return {"en": "EN-US", "pt": "PT-BR", "zh-TW": "ZH-HANT"}.get(code, code.upper())


class DeepLTranslator(Translator):
    name = "deepl"

    def __init__(self, target: str = "en") -> None:
        self.target = deepl_target(target)
        self._client = None

    @property
    def cache_tag(self) -> str:
        return f"deepl:{self.target}"

    def available(self) -> tuple[bool, str]:
        return (True, "") if os.environ.get("DEEPL_AUTH_KEY") else (False, NO_KEY.format("DEEPL_AUTH_KEY"))

    def translate(self, text: str, context: list[str]) -> str:
        import deepl

        if self._client is None:
            key = os.environ.get("DEEPL_AUTH_KEY")
            if not key:
                raise TranslationError("DEEPL_AUTH_KEY not set")
            self._client = deepl.DeepLClient(key)
        res = self._client.translate_text(text, source_lang="ZH", target_lang=self.target,
                                          context=" ".join(context) or None)
        return res.text


CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"]
# Models that accept server-side refusal fallback (`fallbacks="default"`). Haiku 5.5 has none.
_CLAUDE_FALLBACK_OK = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}


class ClaudeTranslator(Translator):
    name = "claude"

    def __init__(self, cfg: ClaudeCfg, target: str = "en") -> None:
        self.cfg = cfg
        self.lang = LANG_NAMES.get(target, target)
        self._client = None

    @property
    def cache_tag(self) -> str:
        return f"claude:{self.cfg.model}:{self.lang}"

    def available(self) -> tuple[bool, str]:
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return True, ""
        if (Path.home() / ".config" / "anthropic").exists():
            return True, "using `ant auth login` profile"
        return False, NO_KEY.format("ANTHROPIC_API_KEY")

    def translate(self, text: str, context: list[str]) -> str:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic(timeout=self.cfg.timeout_s, max_retries=1)
        kwargs = dict(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            system=LLM_SYSTEM_PROMPT.format(lang=self.lang),
            messages=[{"role": "user", "content": llm_user_prompt(text, context)}],
            output_config={"effort": self.cfg.effort},
        )
        if self.cfg.server_fallback and self.cfg.model in _CLAUDE_FALLBACK_OK:
            resp = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self._client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise TranslationError("model declined to translate this line")
        out = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not out:
            raise TranslationError(f"empty response (stop_reason={resp.stop_reason})")
        return out


DEEPSEEK_MODELS = ["deepseek-flash", "deepseek-v4-pro"]


class DeepSeekTranslator(Translator):
    """DeepSeek via its OpenAI-compatible API. deepseek-flash is served by DeepSeek-V4.1-Flash."""

    name = "deepseek"

    def __init__(self, cfg: DeepSeekCfg, target: str = "en") -> None:
        self.cfg = cfg
        self.lang = LANG_NAMES.get(target, target)
        self._client = None

    @property
    def cache_tag(self) -> str:
        return f"deepseek:{self.cfg.model}:{self.lang}"

    def available(self) -> tuple[bool, str]:
        return (True, "") if os.environ.get("DEEPSEEK_API_KEY") else (False, NO_KEY.format("DEEPSEEK_API_KEY"))

    def translate(self, text: str, context: list[str]) -> str:
        from openai import OpenAI

        if self._client is None:
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise TranslationError("DEEPSEEK_API_KEY not set")
            self._client = OpenAI(api_key=key, base_url=self.cfg.base_url, timeout=self.cfg.timeout_s, max_retries=1)
        resp = self._client.chat.completions.create(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT.format(lang=self.lang)},
                {"role": "user", "content": llm_user_prompt(text, context)},
            ],
            max_tokens=4000 if self.cfg.thinking else 512,
            extra_body={"thinking": {"type": "enabled" if self.cfg.thinking else "disabled"}},
        )
        out = (resp.choices[0].message.content or "").strip()
        if not out:
            raise TranslationError("empty response")
        return out
