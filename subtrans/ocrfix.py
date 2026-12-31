"""Clean-up of an OCR'd caption before the local model translates it.

Fixes misreadings that are safe to fix without a model: a dash or ellipsis at the end of a line
read as 一 ("兄弟一", which small models translate as "Brother one"), 呜 read as 鸣, an
interjection's trailing dots read as a colon, 今 read as 令 at the start of a phrase ("令日的胜负"),
and a stuttered first syllable whose dash wasn't read (难难道说 -> 难道说). A caption that is only an exclamation ("嗯……", "呜呜呜") is translated from a
table: the small models turn those into "Okay", "Hmm, one" or "Wheeee".

Measured on 167 recorded captions: 9 of the 31 misread / partial lines change and 1 clean line
("这这是" -> "这是"), with no line made worse for Hy-MT2 and Index-Translate. Each call takes
microseconds.
"""
from __future__ import annotations

import re

_CJK = "㐀-䶿一-鿿"
# characters after which a line-final 一 is a real "one": 第一 唯一 统一 万一 之一 同一 周一 二选一 一对一 ...
# and pairs of characters: 买一送一 三缺一 百里挑一 以一打一 选项一 方案一, but 别打一 is 别打——
_REAL_YI_PREV = "一为第唯统万之同专归十周初高大单逐不合选对比加减乘除如划惟期拜号卷其任二三四五六七八九零〇百千"
_REAL_YI_PAIRS = ("一送", "三缺", "里挑", "一打", "一敌", "选项", "方案")
_TRAIL_YI = re.compile(rf"(?<=[{_CJK}])(?<![{_REAL_YI_PREV}])" + "".join(f"(?<!{p})" for p in _REAL_YI_PAIRS) + rf"一{{1,2}}(?=$|\s|[)）」』])")
_INTERJ = "嗯啊呃哦噢唔额诶欸哎唉哈呜嘿哼呀哇喂"
_TRAIL_COLON = re.compile(rf"(?<=[{_INTERJ}])[:：](?=$|\s)")
# a stuttered first syllable whose dash was not read: 难难道说 -> 难道说. Only before these common
# two-character words, so 哈哈 / 等等 / 谢谢 / names like 桃桃 are left alone.
_STUTTER_WORDS = ("难道", "怎么", "什么", "为什", "这个", "那个", "这是", "那是", "我们", "你们", "他们", "她们", "可是", "但是",
                  "不是", "不要", "不会", "不行", "没有", "真的", "其实", "原来", "居然", "竟然", "这么", "那么", "这样", "那样",
                  "所以", "因为", "如果", "对不", "怎样", "为何", "已经", "当然", "难怪", "到底", "究竟", "莫非", "该不")
_STUTTER = re.compile(r"(?:(?<=^)|(?<=[\s(（，,。！!？?…—]))([%s])\1(?=[%s])" % (
    "".join(sorted({w[0] for w in _STUTTER_WORDS})), _CJK))
# 今 read as 令 (they differ by one stroke): "令日的胜负", "令天". At the start of a phrase 令日 / 令天 /
# 令年 / 令晚 / 令后 is never right, unless it is 令 ("makes") before a longer word: 令天下, 令日本震惊,
# 令年轻人着迷, 令后人敬仰, 令天才也头疼 (but 今天才知道). After another character it can be right (下令日夜兼程, 命令).
_JIN = re.compile(rf"(?<![{_CJK}])令(?=日(?![本月])|天(?!下|才[也们都]|地(?!铁)|空(?!气))|年(?![轻幼])|晚(?!辈)|后(?!人(?!类)|[世来辈]))")


def clean_ocr(text: str, stutter: str = "") -> str:
    """Fix the misreadings that are safe to fix without a model. ``stutter``: what replaces the
    repeated syllable ("" drops it, "…" keeps the stutter visible)."""
    t = _TRAIL_YI.sub("——", text)          # a dash or ellipsis at the end of a line read as 一
    t = _TRAIL_COLON.sub("……", t)          # "嗯：" for "嗯……"
    t = _JIN.sub("今", t)                   # "令日" for "今日"
    t = re.sub("(?<=呜)鸣|鸣(?=呜)", "呜", t)  # 呜呜鸣 for 呜呜呜
    t = re.sub("(?<=呜)鸣", "呜", t)         # 呜鸣鸣: the second 鸣 now follows a 呜

    def fix(m: re.Match) -> str:
        nxt = t[m.end():m.end() + 1]
        return (m.group(1) + stutter) if m.group(1) + nxt in _STUTTER_WORDS else m.group(0)
    return _STUTTER.sub(fix, t)


# --- interjection-only captions: no model needed ------------------------------------------------
_INTERJ_EN = {"嗯": "Mm", "唔": "Mm", "啊": "Ah", "阿": "Ah", "呀": "Ah", "呃": "Uh", "额": "Uh", "哦": "Oh", "噢": "Oh",
              "喔": "Oh", "哎": "Hey", "喂": "Hey", "诶": "Eh", "欸": "Eh", "咦": "Huh", "哈": "Ha", "嘿": "Heh", "呵": "Heh",
              "呜": "Waah", "哇": "Wow", "哼": "Hmph", "嗷": "Aww", "嘶": "Hss", "啧": "Tsk", "嚯": "Whoa", "咳": "Ahem"}
_INTERJ_LONG = {"啊": "Aaaah", "呜": "Waaah", "哈": "Hahaha", "嘿": "Heheh", "呵": "Hehe"}
_PUNCT_EN = (("……", "..."), ("…", "..."), ("——", "—"), ("--", "—"), ("？", "?"), ("！", "!"), ("～", "~"), ("。", "."), ("，", ","),
             ("（", "("), ("）", ")"))


def interjection_translation(text: str) -> str | None:
    """English for a caption that is only an exclamation ("嗯……", "啊？！", "呜呜呜"), else None."""
    m = re.fullmatch(r"([(（]?)\s*([%s])(\2*)\s*([^\w\s]*)" % "".join(_INTERJ_EN), text.strip())
    if not m:
        return None
    lead, ch, more, tail = m.groups()
    if more and ch not in _INTERJ_LONG:
        return None
    word = _INTERJ_LONG[ch] if more else _INTERJ_EN[ch]
    for a, b in _PUNCT_EN:
        tail = tail.replace(a, b)
    return ("(" if lead else "") + word + tail
