from __future__ import annotations

from ..config import TranslateCfg
from .backends import (CLAUDE_MODELS, DEEPSEEK_MODELS, ClaudeTranslator, DeepLTranslator, DeepSeekTranslator,
                       GoogleTranslator, MyMemoryTranslator)
from .base import NoopTranslator, TranslationCache, TranslationError, TranslationService, Translator
from .local import LocalLLMTranslator, find_models, model_label

BACKENDS = ["google", "mymemory", "local", "deepl", "claude", "deepseek", "none"]


def create_translator(cfg: TranslateCfg) -> Translator:
    b = cfg.backend.lower()
    if b == "google":
        return GoogleTranslator(cfg.source_lang, cfg.target_lang)
    if b == "mymemory":
        return MyMemoryTranslator(cfg.source_lang, cfg.target_lang)
    if b == "local":
        return LocalLLMTranslator(cfg.local, cfg.target_lang)
    if b == "deepl":
        return DeepLTranslator(cfg.target_lang)
    if b == "claude":
        return ClaudeTranslator(cfg.claude, cfg.target_lang)
    if b == "deepseek":
        return DeepSeekTranslator(cfg.deepseek, cfg.target_lang)
    if b == "none":
        return NoopTranslator()
    raise ValueError(f"unknown translator backend {cfg.backend!r} (choose from {BACKENDS})")


__all__ = ["BACKENDS", "CLAUDE_MODELS", "DEEPSEEK_MODELS", "create_translator", "find_models", "model_label", "Translator",
           "TranslationCache", "TranslationError", "TranslationService", "NoopTranslator", "LocalLLMTranslator"]
