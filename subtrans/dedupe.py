"""Text normalisation + fuzzy comparison used to decide 'is this a new subtitle?'."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    return _STRIP_RE.sub("", text).lower()


def cjk_count(text: str | None) -> int:
    return len(_CJK_RE.findall(text or ""))


def cjk_ratio(text: str | None) -> float:
    n = normalize(text)
    if not n:
        return 0.0
    return cjk_count(n) / len(n)


# One-character exclamations that animations put up as captions on their own ("唔……", "嗯？").
INTERJECTIONS = set("啊阿呃额嗯唔哦噢喔哎诶欸咦哈嘿呵呜嗷呀哇嘛嘶啧哼嚯咳喂")


def is_interjection(text: str | None) -> bool:
    """The text is a single exclamation character (punctuation around it is ignored)."""
    n = normalize(text)
    return len(n) == 1 and n in INTERJECTIONS


def has_cjk(text: str | None) -> bool:
    return bool(_CJK_RE.search(text or ""))


def similarity(a: str | None, b: str | None) -> float:
    """0-100. Empty strings are only similar to each other."""
    na, nb = normalize(a), normalize(b)
    if not na and not nb:
        return 100.0
    if not na or not nb:
        return 0.0
    return float(fuzz.ratio(na, nb))


def is_same(a: str | None, b: str | None, threshold: float = 85.0) -> bool:
    return similarity(a, b) >= threshold


def is_fragment(part: str | None, whole: str | None, min_coverage: float = 0.75) -> bool:
    """True if ``part`` reads like a piece of ``whole`` (no longer than it, and most of its
    characters appear in it in order), e.g. half a subtitle hidden behind the player's controls."""
    from rapidfuzz.distance import LCSseq

    p, w = normalize(part), normalize(whole)
    if len(p) < 2 or not w or len(p) > len(w):
        return False
    return LCSseq.similarity(p, w) / len(p) >= min_coverage


# English words read into a Chinese line: danmaku drawn across a caption, which the text detector
# then reports as one box. Latin letters (with ' . - inside a word) form one token.
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'’.\-]*")
_OPENERS = "(（[【「『“‘《〈"  # punctuation that can open a caption line


def chinese_span(text: str | None) -> tuple[str, int, int] | None:
    """Pull the Chinese part out of a line that has English danmaku mixed into it.

    Returns ``(cleaned, start, end)``: ``text[start:end]`` runs from the first to the last Chinese
    character (plus punctuation attached to them, such as "(" or "！）"), and ``cleaned`` is that
    span with English words removed. Short all-caps words inside the span are kept ("PRTS", "OK").
    A line of English with a single Chinese character in it is a danmaku line that picked up a
    piece of something underneath: it returns ``("", 0, 0)``. Returns None when there is nothing
    to remove.
    """
    # Danmaku brings words, or lowercase scraps of them ("Th…e"). A lone capital is more likely
    # part of the line itself ("1080P 高清").
    if not text or not any(len(m.group(0)) >= 3 or any(ch.islower() for ch in m.group(0))
                           for m in _LATIN_TOKEN_RE.finditer(text)):
        return None
    n_cjk = cjk_count(text)
    if n_cjk == 1:
        return "", 0, 0
    if n_cjk < 2:
        return None
    idx = [i for i, ch in enumerate(text) if _CJK_RE.match(ch)]
    start, end = idx[0], idx[-1] + 1
    while start > 0 and text[start - 1] in _OPENERS:
        start -= 1
    while end < len(text) and not text[end].isspace() and not text[end].isalnum():
        end += 1

    def drop(m: re.Match) -> str:
        core = m.group(0).strip("'’.-")
        return m.group(0) if 2 <= len(core) <= 4 and core.isupper() else " "

    cleaned = re.sub(r"\s+", " ", _LATIN_TOKEN_RE.sub(drop, text[start:end])).strip()
    if cleaned == text.strip():
        return None
    return cleaned, start, end


def strip_latin_noise(text: str | None) -> str:
    """``text`` with English danmaku words removed if it's a Chinese line, else unchanged."""
    span = chinese_span(text)
    return span[0] if span else (text or "")


def shared_share(a: str | None, b: str | None) -> float:
    """Share of the shorter text's characters found, in order, in the other one (0-1)."""
    from rapidfuzz.distance import LCSseq

    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    return LCSseq.similarity(na, nb) / min(len(na), len(nb))
