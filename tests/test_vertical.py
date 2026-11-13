"""Vertical captions (text written top to bottom in a column), e.g. an end card with
"今日的胜负：" on the right and "阿米娅胜利" on the left."""
from __future__ import annotations

import numpy as np
import pytest

from subtrans.app import caption_order
from subtrans.config import HeuristicsCfg
from subtrans.ocr import TextBox
from subtrans.ocrfix import clean_ocr
from subtrans.scoring import Scorer


def box(x0, y0, x1, y1, text=None, score=0.98) -> TextBox:
    poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return TextBox(poly=poly, text=text, rec_score=score if text else 0.0)


def test_a_column_of_text_has_its_width_as_character_size():
    b = box(93, 96, 161, 343, "阿米娅胜利")
    assert b.vertical and 55 < b.text_h <= 68  # was ~17: width / characters, as for a line
    assert not box(300, 900, 900, 980, "你好，有人吗？").vertical


def test_vertical_captions_are_picked_and_get_a_sensible_line_height():
    s = Scorer(HeuristicsCfg())
    video = (0.0, 0.0, 943.0, 547.0)  # the player, from a real screenshot
    left = box(93, 96, 161, 343, "阿米娅胜利")
    right = box(768, 87, 838, 334, "令日的胜负")
    colon = box(781, 334, 810, 370, "日")  # the column's "：" read on its own
    for b in (left, right, colon):
        b.features.update({"hits": 2.0, "slot_distinct": 1.0})
    picks = s.score_all([left, right, colon], video, None, video_known=True)
    assert sorted(p.text for p in picks) == ["令日的胜负", "阿米娅胜利"]
    assert all(60 <= p.line_height <= 75 for p in picks)  # the overlay's font follows this


def test_pieces_of_a_column_are_joined_but_nothing_else():
    from subtrans.engine import join_columns

    column = box(1090, 189, 1168, 501)  # "日的胜负"
    first = box(1090, 105, 1172, 188)  # "今", cut off by the text detector
    line = box(900, 520, 1400, 580)  # a normal caption line under it
    colon = box(1112, 503, 1140, 530)  # a narrow "：" under the column
    elsewhere = box(100, 300, 180, 380)
    out = join_columns([column, first, line, colon, elsewhere])
    assert len(out) == 4 and all(o is not first for o in out)
    assert column.rect == (1090, 105, 1172, 501)
    two_lines = [box(300, 800, 900, 860), box(300, 870, 900, 930)]  # no vertical box: untouched
    assert [id(o) for o in join_columns(two_lines)] == [id(o) for o in two_lines]


def test_vertical_captions_are_read_right_to_left():
    left, right = (93, 96, 161, 343, 68.0), (768, 87, 838, 334, 70.0)
    assert caption_order([left, right]) == [1, 0]  # "今日的胜负：" then "阿米娅胜利"
    top, bottom = (300, 100, 900, 160, 50.0), (300, 900, 900, 980, 60.0)
    assert caption_order([bottom, top]) == [1, 0]  # lines: top to bottom
    assert caption_order([None, top]) == [0, 1]


def test_jin_read_as_ling_is_fixed_at_the_start_of_a_phrase():
    assert clean_ocr("令日的胜负") == "今日的胜负"
    assert clean_ocr("好的，令晚见") == "好的，今晚见"
    for real in ("下令日夜兼程", "令天下大乱", "命令", "令人难忘", "司令官"):
        assert clean_ocr(real) == real


@pytest.fixture(scope="module")
def engine():
    from subtrans.config import load_config
    from subtrans.engine import SubtitleEngine
    from subtrans.ocr import OcrEngine

    return SubtitleEngine(load_config(use_state=False), OcrEngine(det_limit_side_len=1280))


def test_a_rendered_vertical_caption_is_read_and_picked(engine):
    from PIL import Image, ImageDraw, ImageFont

    from subtrans.samples import FONT_BOLD

    w, h = 1280, 720
    img = Image.new("RGB", (w, h), (205, 120, 60))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT_BOLD), 56)
    d.rectangle((1080, 90, 1180, 520), fill=(250, 245, 240), outline=(20, 20, 20), width=6)
    for k, ch in enumerate("今日的胜负"):  # one character under the other
        d.text((1102, 110 + k * 78), ch, font=font, fill=(10, 10, 10))
    frame = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    engine.diff.video_rect = lambda: (0.0, 0.0, float(w), float(h))  # as when the video is playing
    for k in range(3):
        res = engine.process(frame, t=k * 0.5, force=True)
    assert [p.text for p in res.picks] == ["今日的胜负"]
