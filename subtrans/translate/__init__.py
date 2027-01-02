from __future__ import annotations

from dataclasses import replace

from ..config import TranslateCfg
from .backends import (CLAUDE_MODELS, DEEPSEEK_MODELS, ClaudeTranslator, DeepLTranslator, DeepSeekTranslator,
                       GoogleTranslator, MyMemoryTranslator)
from .base import NoopTranslator, TranslationCache, TranslationError, TranslationService, Translator
from .local import LocalLLMTranslator, find_models, model_label

BACKENDS = ["google", "mymemory", "local", "deepl", "claude", "deepseek", "none"]

BACKEND_LABELS = {
    "google": "Google (free)",
    "mymemory": "MyMemory (free)",
    "local": "Local (offline)",
    "deepl": "DeepL",
    "claude": "Claude",
    "deepseek": "DeepSeek",
    "none": "None (show Chinese)",
}


def create_translator(cfg: TranslateCfg) -> Translator:
    # Each translator gets its own copy of its settings. A line can still be on its way when another
    # model is picked: sharing them, the old model's answer was cached under the new model's name.
    b = cfg.backend.lower()
    if b == "google":
        return GoogleTranslator(cfg.source_lang, cfg.target_lang)
    if b == "mymemory":
        return MyMemoryTranslator(cfg.source_lang, cfg.target_lang)
    if b == "local":
        return LocalLLMTranslator(replace(cfg.local), cfg.target_lang)
    if b == "deepl":
        return DeepLTranslator(cfg.target_lang)
    if b == "claude":
        return ClaudeTranslator(replace(cfg.claude), cfg.target_lang)
    if b == "deepseek":
        return DeepSeekTranslator(replace(cfg.deepseek), cfg.target_lang)
    if b == "none":
        return NoopTranslator()
    raise ValueError(f"unknown translator backend {cfg.backend!r} (choose from {BACKENDS})")


__all__ = ["BACKENDS", "BACKEND_LABELS", "CLAUDE_MODELS", "DEEPSEEK_MODELS", "create_translator", "find_models", "model_label", "Translator",
           "TranslationCache", "TranslationError", "TranslationService", "NoopTranslator", "LocalLLMTranslator"]
