"""OCR-misread captions: the clean-up before translation and the surer re-reading of a line."""
from __future__ import annotations

import pytest

from subtrans.config import LocalCfg, SubtitleCfg
from subtrans.engine import CaptionSlots, SubtitleState
from subtrans.ocrfix import clean_ocr, interjection_translation
from subtrans.translate.local import LocalLLMTranslator


@pytest.mark.parametrize("ocr, fixed", [
    ("兄弟一", "兄弟——"),  # a dash read as 一 ("Brother one")
    ("(而她的真正目的就是一", "(而她的真正目的就是——"),
    ("呜呜鸣", "呜呜呜"),
    ("呜鸣鸣 博士不会出事吧", "呜呜呜 博士不会出事吧"),
    ("难难道说！比起菌始汤", "难道说！比起菌始汤"),  # a stutter whose dash wasn't read
    ("嗯：", "嗯……"),
])
def test_safe_misreadings_are_fixed(ocr, fixed):
    assert clean_ocr(ocr) == fixed


@pytest.mark.parametrize("text", ["我们是第一", "万一", "星期一", "二选一", "合二为一", "哈哈哈", "等等我", "桃桃，你",
                                  "获胜者：", "一鸣惊人", "你是我的唯一 我爱你"])
def test_real_text_is_left_alone(text):
    assert clean_ocr(text) == text


def test_exclamation_only_captions_get_a_fixed_translation():
    assert interjection_translation("嗯——") == "Mm—"
    assert interjection_translation("呜呜呜") == "Waaah"
    assert interjection_translation("欸？") == "Eh?"
    assert interjection_translation("哈哈哈哈！") == "Hahaha!"
    assert interjection_translation("博士？！") is None
    assert interjection_translation("嗯对，我到楼下了") is None


def test_local_translator_cleans_up_before_asking_the_model(monkeypatch):
    tr = LocalLLMTranslator(LocalCfg())
    sent = []
    monkeypatch.setattr(tr, "_chat", lambda user, retry_hint: sent.append(user) or "Brother—")
    assert tr.translate("兄弟一", []) == "Brother—" and sent == ["兄弟——"]
    assert tr.translate("呜呜呜", []) == "Waaah" and len(sent) == 1  # no model call
    assert tr.cache_tag.endswith(":f2")  # translations cached before the clean-up aren't reused
    ja = LocalLLMTranslator(LocalCfg(), target="ja")
    monkeypatch.setattr(ja, "_chat", lambda user, retry_hint: "うわーん")
    assert ja.translate("呜呜呜", []) == "うわーん"  # the table is English only


R = (300, 900, 900, 980)


def test_a_surer_reading_of_a_line_just_shown_replaces_it():
    st = SubtitleState(SubtitleCfg())
    assert st.update("溥士人呢？", 0.0, R, conf=0.58) == "溥士人呢？"  # caught still animating in
    assert st.update("博士人呢？", 0.4, R, conf=0.99) == "博士人呢？"  # read properly a scan later
    assert st.update("溥士人呢？", 0.8, R, conf=0.6) is None  # a worse reading doesn't swap it back
    assert st.current == "博士人呢？"


def test_a_surer_reading_only_counts_soon_after_and_by_a_margin():
    st = SubtitleState(SubtitleCfg())
    st.update("鲸鱼不生立", 0.0, R, conf=0.32)
    assert st.update("鲸鱼不生蛋", 0.4, R, conf=0.38) is None  # not surer by enough
    assert st.update("鲸鱼不生蛋", 2.5, R, conf=0.99) is None  # too late: it's the line shown by now
    st2 = SubtitleState(SubtitleCfg())
    st2.update("鲸鱼不生立", 0.0, R)  # no confidence known (e.g. ocr.trim_mixed_lines off)
    assert st2.update("鲸鱼不生蛋", 0.4, R, conf=0.99) is None


def test_caption_slots_pass_the_confidence_on():
    slots = CaptionSlots(SubtitleCfg())
    assert [e[1] for e in slots.update([("溥士人呢？", R, 0.58)], 0.0)] == ["溥士人呢？"]
    assert [e[1] for e in slots.update([("博士人呢？", R, 0.99)], 0.4)] == ["博士人呢？"]
    assert slots.update([("博士人呢？", R)], 0.8) == []  # two-item picks still work
