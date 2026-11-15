"""Fast tests (no OCR model): dedupe, subtitle state machine, scoring, tracker, lock region, config."""
from __future__ import annotations

import json

import numpy as np
import pytest

from subtrans.config import HeuristicsCfg, LockCfg, SubtitleCfg, load_config
from subtrans.dedupe import cjk_ratio, has_cjk, is_same, normalize, similarity
from subtrans.engine import SubtitleState, compute_lock_rect
from subtrans.ocr import TextBox
from subtrans.scoring import Scorer
from subtrans.tracker import Tracker


def box(x0, y0, x1, y1, text=None, score=0.98) -> TextBox:
    poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return TextBox(poly=poly, text=text, rec_score=score if text else 0.0)


FRAME = np.zeros((1080, 1920, 3), np.uint8)
REF = (0.0, 0.0, 1920.0, 1080.0)


# ----------------------------------------------------------------- dedupe
def test_normalize_strips_punctuation_and_space():
    assert normalize(" 你好，世界！ ") == "你好世界"
    assert normalize("Hello, World") == "helloworld"


def test_ocr_jitter_counts_as_same_subtitle():
    a = "我们明天早上八点在学校门口见面吧"
    assert is_same(a, "我们明天早上八点在学校门口见面吧。")  # punctuation
    assert is_same(a, "我们明天早上八点在学校门囗见面吧")  # one misread char (口 -> 囗)
    assert not is_same(a, "你确定这个计划真的可行吗")
    assert similarity("", "") == 100 and similarity("a", "") == 0


def test_cjk_helpers():
    assert has_cjk("abc 中") and not has_cjk("abc")
    assert cjk_ratio("中文") == 1.0 and cjk_ratio("ab中文") == 0.5


# ---------------------------------------------------------- state machine
def test_subtitle_state_dedupes_and_clears():
    st = SubtitleState(SubtitleCfg(similarity_threshold=85, stability_frames=1, clear_after_s=1.0))
    assert st.update("你确定这个计划真的可行吗", 0.0) == "你确定这个计划真的可行吗"
    assert st.update("你确定这个计划真的可行吗。", 0.4) is None  # jitter
    assert st.update(None, 0.8) is None  # brief miss: keep showing
    assert st.update(None, 1.6) == ""  # gone long enough: clear
    assert st.update("别担心，一切都会好起来的", 2.0) == "别担心，一切都会好起来的"


def test_subtitle_state_stability_frames():
    st = SubtitleState(SubtitleCfg(stability_frames=2))
    assert st.update("前方高能预警", 0.0) is None
    assert st.update("前方高能预警", 0.4) == "前方高能预警"


# ----------------------------------------------------------------- scoring
def test_centered_bottom_text_beats_corner_and_top_text():
    s = Scorer(HeuristicsCfg())
    boxes = [
        box(640, 900, 1280, 960, "我们明天早上八点在学校门口见面吧"),  # bottom centre
        box(1600, 40, 1880, 80, "哔哩哔哩 bilibili"),  # corner watermark
        box(700, 100, 1200, 150, "前方高能预警前方高能"),  # top centre (danmaku-ish)
        box(40, 960, 400, 1000, "1234人正在看"),  # bottom-left page text
    ]
    pick = s.score(boxes, REF, None)
    assert pick is not None and pick.text == "我们明天早上八点在学校门口见面吧"
    assert boxes[0].score > max(b.score for b in boxes[1:]) + 2


def test_moving_and_pattern_text_excluded_or_penalised():
    s = Scorer(HeuristicsCfg())
    mv = box(640, 900, 1280, 960, "哈哈哈哈哈哈")
    mv.flags.add("moving")
    ts = box(860, 900, 1060, 940, "12:34 / 45:00")
    pick = s.score([mv, ts], REF, None)
    assert pick is None
    assert "pattern" in ts.flags


def test_static_text_penalised_unless_spot_has_changed():
    s = Scorer(HeuristicsCfg())
    a = box(640, 900, 1280, 960, "我们明天早上八点见面")
    a.flags.add("static")
    a.features["slot_distinct"] = 1
    b = box(640, 900, 1280, 960, "我们明天早上八点见面")
    b.flags.add("static")
    b.features["slot_distinct"] = 3  # paused video on a subtitle spot
    s.score([a], REF, None)
    s.score([b], REF, None)
    assert b.score > a.score + 2


def test_two_line_and_bilingual_merge():
    s = Scorer(HeuristicsCfg())
    zh = box(660, 880, 1260, 930, "你确定这个计划真的可行吗")
    en = box(700, 935, 1220, 975, "Are you sure this plan works?")
    pick = s.score([zh, en], REF, None)
    assert pick is not None
    assert pick.lines == ["你确定这个计划真的可行吗", "Are you sure this plan works?"]
    assert pick.text == "你确定这个计划真的可行吗"  # translate_only_cjk_lines drops the English line


def test_nothing_chosen_below_min_score():
    s = Scorer(HeuristicsCfg())
    assert s.score([box(1600, 40, 1880, 80, "哔哩哔哩")], REF, None) is None


def test_locked_mode_ignores_vertical_prior():
    s = Scorer(HeuristicsCfg())
    band = (0.0, 0.0, 1280.0, 160.0)
    b = box(340, 50, 940, 105, "别担心，一切都会好起来的")
    assert s.score([b], band, None, locked=True) is not None


# ----------------------------------------------------------------- tracker
def run_tracker(tr: Tracker, frames: list[list[TextBox]], dt: float = 0.5):
    for i, boxes in enumerate(frames):
        t = i * dt
        tr.associate(boxes, FRAME, t)
        tr.update(boxes, t)
    return frames[-1]


def test_danmaku_flagged_moving_even_without_box_overlap():
    tr = Tracker(danmaku_min_px_per_s=40)
    frames = [[box(1500 - 150 * i, 200, 1600 - 150 * i, 240, "awsl")] for i in range(3)]  # 300 px/s, no overlap
    last = run_tracker(tr, frames)
    assert "moving" in last[0].flags


def test_constant_text_becomes_static_and_subtitle_spot_changes():
    tr = Tracker(static_seconds=3.0)
    subs = ["我们明天早上八点见面", "你确定这个计划真的可行吗", "别担心一切都会好"]
    frames = []
    for i in range(10):
        s = subs[(i // 3) % 3]
        w = 30 * len(s)
        frames.append([box(1600, 40, 1880, 80, "哔哩哔哩"), box(960 - w // 2, 900, 960 + w // 2, 950, s)])
    last = run_tracker(tr, frames)
    wm, sub = last
    assert "static" in wm.flags
    assert "static" not in sub.flags
    assert sub.features["slot_distinct"] >= 3


def test_reuse_text_when_pixels_unchanged():
    tr = Tracker()
    frame = np.full((200, 400, 3), 255, np.uint8)
    frame[50:90, 50:300] = 0
    b1 = box(50, 50, 300, 90, "固定文字")
    tr.associate([b1], frame, 0.0)
    tr.update([b1], 0.0)
    b2 = box(50, 50, 300, 90)
    tr.associate([b2], frame, 0.5)
    assert b2.text == "固定文字" and "reused" in b2.flags


# -------------------------------------------------------------- lock rect
def test_lock_rect_from_samples():
    cfg = LockCfg(min_samples=3, pad_lines=1.0, widen_x=1.0)
    samples = [(700, 900, 1200, 950), (650, 902, 1250, 952), (720, 898, 1180, 948)]
    r = compute_lock_rect(samples, [50, 50, 50], cfg)
    assert r is not None
    left, top, w, h = r
    assert top <= 898 - 50 + 1 and top + h >= 952 + 49
    assert left <= 650 and left + w >= 1250
    # with a known video area the band spans its full width
    r2 = compute_lock_rect(samples, [50] * 3, cfg, video_rect=(60, 150, 1340, 1000))
    assert r2[0] == 60 and r2[2] == 1280


def test_lock_rect_needs_enough_samples():
    assert compute_lock_rect([(0, 0, 10, 10)], [10], LockCfg(min_samples=5)) is None


# ------------------------------------------------------------------ config
def test_config_layers(tmp_path):
    cfgfile = tmp_path / "config.yaml"
    cfgfile.write_text("capture:\n  interval_s: 0.25\nheuristics:\n  weights:\n    center: 9\n", encoding="utf-8")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"overlay": {"font_size": 40}}), encoding="utf-8")
    cfg = load_config(cfgfile, state)
    assert cfg.capture.interval_s == 0.25
    assert cfg.heuristics.weights["center"] == 9 and "vpos" in cfg.heuristics.weights  # merged, not replaced
    assert cfg.overlay.font_size == 40
    cfg.set("translate.backend", "claude")
    cfg.save_state()
    assert json.loads(state.read_text(encoding="utf-8"))["translate"]["backend"] == "claude"
    with pytest.raises(KeyError):
        cfg.set("translate.nope", 1)


# ------------------------------------------------------------- text memory
from subtrans.framediff import FrameDiff  # noqa: E402
from subtrans.tracker import memory_coverage  # noqa: E402


def test_memory_coverage_catches_merged_and_partial_boxes():
    mem = {normalize("1234人正在看，已装填5678 条弹幕"): 0.0, normalize("十分钟学会做红烧肉"): 0.0,
           normalize("直播"): 0.0, normalize("哔哩哔哩 bilibili"): 0.0}
    assert memory_coverage(normalize("倍速 1234人正在看，已装填5678 条弹幕"), mem) >= 0.75  # two lines merged
    assert memory_coverage(normalize("1234人正在看， 条弹幕"), mem) >= 0.75  # half read
    assert memory_coverage(normalize("红烧肉"), mem) >= 0.75  # half covered by a window
    # real subtitles are not suppressed, even when they contain a short nav word
    assert memory_coverage(normalize("我们去直播间吧"), mem) < 0.5
    assert memory_coverage(normalize("你确定这个计划真的可行吗"), mem) < 0.5


def _run(tr: Tracker, s: Scorer, frames: list[list[TextBox]], dt: float = 0.5):
    pick = None
    for i, boxes in enumerate(frames):
        t = i * dt
        tr.associate(boxes, FRAME, t)
        tr.update(boxes, t)
        pick = s.score(boxes, REF, pick)
    return pick, frames[-1]


def test_partial_static_page_text_never_becomes_subtitle():
    tr, s = Tracker(static_seconds=3.0), Scorer(HeuristicsCfg())
    page = [box(1600, 300, 1880, 340, "十分钟学会做红烧肉"), box(40, 1000, 520, 1040, "1234人正在看，已装填5678 条弹幕")]
    frames = [list(page) for _ in range(10)]  # long enough to be remembered as static
    # then (window moved / OCR merged lines) fragments show up in the worst possible place: bottom centre
    frames += [[box(860, 900, 1060, 950, "红烧肉")] for _ in range(3)]
    pick, last = _run(tr, s, frames)
    assert pick is None and "known_static" in last[0].flags
    frames2 = [list(page) for _ in range(10)]
    frames2 += [[box(560, 900, 1360, 950, "倍速 1234人正在看，已装填5678 条弹幕")] for _ in range(3)]
    pick, _ = _run(Tracker(static_seconds=3.0), s, frames2)
    assert pick is None


def test_danmaku_fragment_merged_with_other_text_is_excluded():
    tr, s = Tracker(danmaku_min_px_per_s=40), Scorer(HeuristicsCfg())
    frames = [[box(1500 - 150 * i, 200, 1700 - 150 * i, 240, "第一次看到这里")] for i in range(4)]
    frames += [[box(800, 900, 1120, 950, "哔第一次着到这里")] for _ in range(3)]  # OCR'd with a typo + extra char
    pick, last = _run(tr, s, frames)
    assert pick is None and "known_moving" in last[0].flags


def test_subtitle_quoted_by_danmaku_is_still_picked_at_subtitle_spot():
    tr, s = Tracker(danmaku_min_px_per_s=40), Scorer(HeuristicsCfg())
    quote = "下次再迟到我就不等你了"
    frames = [[box(1500 - 150 * i, 200, 1800 - 150 * i, 240, quote)] for i in range(4)]  # danmaku quoting the line
    for line in ("我们明天早上八点见面", "你确定这个计划可行吗", quote):  # subtitles at the usual spot
        w = 30 * len(line)
        frames += [[box(960 - w // 2, 900, 960 + w // 2, 950, line)] for _ in range(3)]
    pick, _ = _run(tr, s, frames)
    assert pick is not None and pick.text == quote


def test_video_area_ignores_a_window_popping_up():
    from subtrans.samples import make_sequence

    fd = FrameDiff()
    seq = make_sequence(n=40, dt=0.4, occluder=(20, 26, (0, 640, 560, 1080)))
    rects = []
    for fr in seq:
        fd.update_motion(fd.small(fr.image))
        rects.append(fd.video_rect())
    before = rects[19]
    assert before is not None
    from subtrans.framediff import _iou
    for r in rects[20:]:  # during and after the pop-up
        assert r is not None and _iou(r, before) > 0.95, (r, before)  # old heatmap settings: 0.82


# ---------------------------------------------- real-video regressions (Bilibili run, 2026-11-10)
def test_line_split_by_the_progress_bar_is_joined():
    s = Scorer(HeuristicsCfg())
    left = box(349, 1053, 520, 1168, "(而她")  # the player's progress bar cut the subtitle in two
    right = box(647, 1050, 1223, 1173, "真正目的就是")
    left.features["hits"] = 1  # the split just happened
    video = (133.0, 430.0, 1543.0, 1226.0)  # coordinates from the real 2256x1504 screen
    pick = s.score([right, left], video, None, video_known=True)
    assert pick is not None and pick.text == "(而她真正目的就是"
    assert pick.rect[0] == 349 and pick.rect[2] == 1223


def test_fragment_of_current_subtitle_is_not_a_new_line():
    st = SubtitleState(SubtitleCfg())
    assert st.update("(而她的真正目的就是——)", 0.0)
    assert st.update("真正目的就是", 0.4) is None  # half hidden behind the controls
    assert st.update("日的就是", 0.8) is None  # OCR misread of a fragment
    assert st.update("(而她的真正目的就是——)", 1.2) is None
    assert st.update("你确定这个计划真的可行吗", 1.6) == "你确定这个计划真的可行吗"


def test_offcenter_caption_inside_the_video_is_accepted():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    cap = box(867, 849, 1491, 954, "小猫~肉丸熟了哦~")  # next to the speaker, not bottom-centre
    pick = s.score([cap], video, None, video_known=True)
    assert pick is not None and "offcenter" in cap.flags
    assert s.score([box(867, 849, 1491, 954, "小猫~肉丸熟了哦~")], video, None, video_known=False) is None
    wm = box(1300, 450, 1520, 520, "初维开bilibili")  # watermark in the top corner of the video
    assert s.score([wm], video, None, video_known=True) is None


def test_window_switch_resets_positions_but_keeps_text_memory():
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    eng = SubtitleEngine(Config(), ocr=None)
    for t in (0.0, 0.4):  # on screen for two scans: text that stands still
        page = [box(100, 60 * k, 400, 60 * k + 40, f"页面文字{k}") for k in range(12)]
        eng.tracker.associate(page, FRAME, t)
        eng.tracker.update(page, t)
    eng.tracker.static_mem["十分钟学会做红烧肉"] = 0.0
    other_window = [box(900, 30 + 70 * k, 1500, 30 + 70 * k + 30, f"别的窗口{k}") for k in range(12)]
    assert eng._check_layout(other_window) is True
    assert eng.tracker.tracks == {} and eng.diff.video_rect() is None
    assert "十分钟学会做红烧肉" in eng.tracker.static_mem
    eng.tracker.associate(other_window, FRAME, 0.5)
    assert eng._check_layout(other_window) is False  # same layout again: no reset


def test_wobbly_or_animated_subtitle_box_is_not_danmaku():
    """Real subtitles were flagged as danmaku when their detected box shifted between scans."""
    tr = Tracker(danmaku_min_px_per_s=40)
    text = "(不，阿米娅，你太天真了……)"
    # box edges pick up the brackets / ellipsis or not: width and centre wobble
    wobble = [(294, 1456), (330, 1400), (294, 1456), (350, 1380), (300, 1450)]
    frames = [[box(x0, 1017, x1, 1137, text)] for x0, x1 in wobble]
    assert "moving" not in run_tracker(tr, frames, dt=0.4)[0].flags
    # zoom-in animation: grows around its centre
    tr2 = Tracker(danmaku_min_px_per_s=40)
    zoom = [[box(560 - 20 * k, 600 - 8 * k, 850 + 20 * k, 700 + 8 * k, "(等等！)")] for k in range(5)]
    assert "moving" not in run_tracker(tr2, zoom, dt=0.4)[0].flags
    # sliding to the right is never danmaku on Bilibili
    tr3 = Tracker(danmaku_min_px_per_s=40)
    right = [[box(200 + 150 * k, 300, 400 + 150 * k, 340, "向右移动")] for k in range(4)]
    assert "moving" not in run_tracker(tr3, right, dt=0.4)[0].flags


def test_watermark_in_top_corner_is_never_a_subtitle_even_near_last_pick():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    top_caption = box(694, 440, 1463, 703, "哈哈哈哈！看把小猫紧张的")
    prev = s.score([top_caption], video, None, video_known=True)
    wm = box(1304, 458, 1406, 501, "初维开")  # small, top-right of the video, inside prev's zone
    wm.features["slot_distinct"] = 2
    assert s.score([wm], video, prev, video_known=True) is None and "corner" in wm.flags


def test_big_or_short_offcenter_captions_are_accepted():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    big = box(710, 598, 1410, 733, "来~快趁热吃吧！")  # taller than a normal subtitle line
    assert s.score([big], video, None, video_known=True) is not None
    short = box(497, 613, 807, 722, "博士？！")  # two characters, drawn big
    assert s.score([short], video, None, video_known=True) is not None


def test_unread_boxes_inside_the_video_are_read_first():
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    class FakeOcr:
        two_stage_available = True
        last_timings: dict = {}

        def __init__(self):
            self.read: list[str] = []

        def detect(self, frame):
            # 12 page-text boxes near the bottom-centre of the *screen*, 1 caption inside the video
            page = [box(800 + 10 * k, 1000 + 5 * k, 1100 + 10 * k, 1030 + 5 * k) for k in range(12)]
            for k, b in enumerate(page):
                b.features["name"] = f"page{k}"
            cap = box(300, 300, 600, 380)
            cap.features["name"] = "caption"
            return page + [cap]

        def recognize(self, frame, boxes):
            for b in boxes:
                self.read.append(b.features["name"])
                b.text, b.rec_score = "文字", 0.9

    cfg = Config()
    cfg.ocr.max_rec_candidates = 4
    ocr = FakeOcr()
    eng = SubtitleEngine(cfg, ocr)
    eng.diff.video_rect = lambda: (100, 200, 900, 650)  # video area known (top-left of the screen)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    eng.process(frame, t=0.0, force=True)
    assert "caption" in ocr.read


# ------------------------------------------- danmaku on (English danmaku over the captions)
def test_english_danmaku_read_into_a_caption_is_removed():
    from subtrans.dedupe import chinese_span, strip_latin_noise

    # readings from a real Bilibili recording with (English) danmaku on
    assert strip_latin_noise("AAAAAAAAA啊啊啊啊n 好烫！！！") == "啊啊啊啊 好烫！！！"
    assert strip_latin_noise("(哈基煌，你已经输yhy!arewe playing mind") == "(哈基煌，你已经输"
    assert strip_latin_noise("博士?Uikag. why is someone saying my lines?") == "博士?"
    assert strip_latin_noise("Lsovethinn A个熟女只会是这种下场") == "个熟女只会是这种下场"
    assert strip_latin_noise("rel inte啊ence迷迭香别这样，好痒哦") == "啊 迷迭香别这样，好痒哦"
    # the watermark under an English danmaku line is all that's Chinese: the span is just that
    assert chinese_span("That cat is so pickyh my god, a dopOsloidori!初维开")[0] == "初维开"
    # an English line with a single Chinese character picked up from underneath: nothing to keep
    assert strip_latin_noise("hat means AmiyaBlaze, what are you talking about场Get Zhuang") == ""
    # untouched: pure Chinese, pure English, short all-caps words inside a Chinese line
    assert chinese_span("(这一切其实都是煌的计谋)") is None
    assert chinese_span("Watch your eyes!") is None
    assert strip_latin_noise("我们去KFC吧 abc") == "我们去KFC吧"


def test_ocr_cuts_the_box_down_to_the_chinese_part():
    from types import SimpleNamespace

    from subtrans.ocr import OcrEngine

    raw = "(哈基煌，你已经输yhy!arewe playing mind"
    chars = [c for c in raw if not c.isspace()]
    # CTC columns: 9 Chinese characters spaced 10 columns apart, then the English squeezed in
    cols = [10 * k + 5 for k in range(9)] + [95 + 3 * k for k in range(len(chars) - 9)]
    info = SimpleNamespace(words=[chars], word_cols=[cols], line_txt_len=200.0)
    b = box(430, 715, 1550, 820, raw)
    crop = np.zeros((105, 1120, 3), np.uint8)
    OcrEngine._trim_mixed(b, raw, info, crop)
    assert b.text == "(哈基煌，你已经输"
    assert b.x0 == pytest.approx(430, abs=1) and 900 < b.x1 < 1050  # the English part is cut off
    assert b.trim is not None and b.features["glyph"] == pytest.approx(56, abs=1)


def test_caption_box_growing_or_shrinking_on_one_side_is_not_danmaku():
    """Danmaku joining or leaving the end of a caption's box moves only that edge."""
    tr = Tracker(danmaku_min_px_per_s=40)
    text = "啊，迷迭香别这样，好痒哦"
    edges = [(218, 1234), (218, 1091), (211, 1097), (215, 1095), (120, 1091), (116, 1093)]  # real boxes
    frames = [[box(x0, 541, x1, 646, text)] for x0, x1 in edges]
    assert "moving" not in run_tracker(tr, frames, dt=0.4)[0].flags
    # real danmaku: both edges move left together
    tr2 = Tracker(danmaku_min_px_per_s=40)
    scroll = [[box(1200 - 120 * k, 300, 1600 - 120 * k, 340, "Why are we playing mind games again?")] for k in range(4)]
    assert "moving" in run_tracker(tr2, scroll, dt=0.4)[0].flags


def test_misread_of_the_same_line_is_not_a_new_line():
    st = SubtitleState(SubtitleCfg())
    r = (148, 567, 1576, 742)
    assert st.update("(这家伙！居然对背色这么狠！）出", 0.0, r)
    assert st.update("(这家伙！唐然对自己这么狼！", 0.4, (152, 571, 1532, 733)) is None  # danmaku crossing it
    assert st.update("（这家伙！居然对崗臣这么狠！）", 0.8, r) is None
    # a different line at the same spot is news
    assert st.update("小猫快过来罢！", 1.2, (150, 570, 1400, 740)) == "小猫快过来罢！"

    st = SubtitleState(SubtitleCfg())
    two = (293, 501, 1409, 668)
    assert st.update("煌 你 定以为贝夔身 汤 多 就会 得到小猫的青睐吧？", 0.0, two)
    # only line 1 read this time, garbled differently: part of the same caption
    assert st.update("煌 你 定以为风要身上汤汁多就会", 0.4, (300, 430, 1420, 590)) is None
    assert st.update("煌 你一定以为冥要身上汤计就会 到小猫的青睐吧？", 0.8, (297, 494, 1411, 672)) is None

    st = SubtitleState(SubtitleCfg())
    assert st.update("兒弟", 0.0, (983, 696, 1276, 876))
    assert st.update("兄弟…", 0.4, (979, 704, 1449, 882)) is None

    st = SubtitleState(SubtitleCfg())
    assert st.update("难道说！比起菌菇汤 小猫其实更喜欢", 0.0, (107, 492, 1139, 725))
    # line 1 faded out and line 2 finished: new words, so it's news
    assert st.update("小猫其实更喜欢番茄汤吗？！", 0.4, (137, 602, 1077, 700)) == "小猫其实更喜欢番茄汤吗？！"
    # without positions the rule is off
    st = SubtitleState(SubtitleCfg())
    assert st.update("(这家伙！居然对背色这么狠！）出", 0.0)
    assert st.update("(这家伙！唐然对自己这么狼！", 0.4)


def test_left_aligned_two_line_caption_is_merged():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    l1 = box(256, 978, 1169, 1064, "真是的，煌你总是是太粗心啦")
    l2 = box(254, 1064, 520, 1149, "是吧博士？")  # short second line, same left edge
    pick = s.score([l1, l2], video, None, video_known=True)
    assert pick is not None and pick.text == "真是的，煌你总是是太粗心啦 是吧博士？"


def test_small_text_in_a_tall_trimmed_box_counts_as_small_in_the_corner():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    # the watermark left over after cutting an English danmaku line off it: the box is as tall as
    # the danmaku rows, but the characters are small (25 px apart)
    wm = box(1290, 448, 1407, 524, "初维开")
    wm.features.update({"glyph": 25.0, "slot_distinct": 3.0})
    assert s.score([wm], video, None, video_known=True) is None and "corner" in wm.flags


def test_stray_letters_and_player_labels():
    from subtrans.dedupe import chinese_span, strip_latin_noise

    assert strip_latin_noise("Th但是你错了一点，我往身上倒的是菌e") == "但是你错了一点，我往身上倒的是菌"
    assert strip_latin_noise("e小猫其实更喜欢番茄汤吗？") == "小猫其实更喜欢番茄汤吗？"
    assert chinese_span("1080P 高清   倍速") is None  # player label: left alone so ignore patterns still see it


def test_chinese_word_in_a_scrolling_english_danmaku_is_flagged_moving():
    """"细节：Yes I Am FIRE～" scrolls; its trimmed Chinese part changes width with the reading."""
    tr = Tracker(danmaku_min_px_per_s=40)
    frames = []
    for k, (x0, x1, txt) in enumerate([(1252, 1397, "细节："), (1100, 1192, "细节"), (950, 1095, "细节："),
                                        (800, 892, "细节")]):
        b = box(x0, 642, x1, 695, txt)
        b.trim = (0.0, 0.3)  # cut down from the whole danmaku line
        frames.append([b])
    assert "moving" in run_tracker(tr, frames, dt=0.4)[0].flags


# ------------------------------------------------------------- several captions at once
def test_top_and_bottom_captions_are_both_picked():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    top = box(451, 533, 1262, 637, "(木嘿嘿嘿~小猫~小猫")  # stylised caption at the top
    bottom = box(564, 1072, 1213, 1187, "(想要独占小猫!)")  # normal subtitle
    for b in (top, bottom):
        b.features["slot_distinct"] = 2.0
    picks = s.score_all([top, bottom], video, None, video_known=True)
    assert [p.text for p in picks] == ["(想要独占小猫!)", "(木嘿嘿嘿~小猫~小猫"]
    # one caption only when asked for, or before the video area is known
    assert len(s.score_all([top, bottom], video, None, video_known=True, max_captions=1)) == 1
    assert len(Scorer(HeuristicsCfg()).score_all([top, bottom], video, None, video_known=False)) == 1


def test_second_caption_must_be_inside_the_video_and_not_part_of_the_first():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    sub = box(324, 1060, 1241, 1152, "不，阿米娅，你太天真了")
    page = box(100, 1300, 900, 1360, "十分钟学会做红烧肉的秘诀")  # below the player
    picks = s.score_all([sub, page], video, None, video_known=True)
    assert [p.text for p in picks] == ["不，阿米娅，你太天真了"]


def test_caption_slots_keep_each_caption_apart():
    from subtrans.engine import CaptionSlots

    cs = CaptionSlots(SubtitleCfg())
    top, bottom = (451, 533, 1262, 637), (564, 1072, 1213, 1187)
    ev = cs.update([("(想要独占小猫!)", bottom)], 0.0)
    assert [(e[1]) for e in ev] == ["(想要独占小猫!)"]
    b_slot = ev[0][0]
    ev = cs.update([("(想要独占小猫!)", bottom), ("(木嘿嘿嘿~小猫~小猫", top)], 0.4)
    assert [e[1] for e in ev] == ["(木嘿嘿嘿~小猫~小猫"] and ev[0][0] != b_slot
    t_slot = ev[0][0]
    # the same lines again (one misread): nothing new
    assert cs.update([("(想要独占小猫！)", bottom), ("(木嘿嘿嘿~小猫~小", top)], 0.8) == []
    # the bottom line changes; the top one stays
    ev = cs.update([("(居然从一开始就想霸占小猫吗？", bottom), ("(木嘿嘿嘿~小猫~小猫", top)], 1.2)
    assert ev == [(b_slot, "(居然从一开始就想霸占小猫吗？", bottom)]
    # the top caption ends: cleared on its own after clear_after_s
    assert cs.update([("(居然从一开始就想霸占小猫吗？", bottom)], 1.6) == []
    assert cs.update([("(居然从一开始就想霸占小猫吗？", bottom)], 3.0) == [(t_slot, "", None)]
    # a caption elsewhere replacing the only one: the old one goes at once
    ev = cs.update([("嘿嘿嘿", (1124, 547, 1451, 675))], 3.4)
    assert (b_slot, "", None) in ev and any(e[1] == "嘿嘿嘿" for e in ev)


def test_piece_of_a_shown_caption_does_not_become_its_own_caption():
    from subtrans.engine import CaptionSlots

    cs = CaptionSlots(SubtitleCfg())
    line = (293, 501, 1409, 668)
    cs.update([("煌你一定以为只要身上汤汁多就会 得到小猫的青睐吧？", line)], 0.0)
    # the merge missed one box this time: the caption plus a scrap of it
    ev = cs.update([("得到小猫的青睐吧？", (293, 581, 911, 668)), ("汤汁多就会", (1057, 507, 1409, 590))], 0.4)
    assert ev == []


def test_offcenter_caption_is_translated_early_but_shown_on_its_second_sighting():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    cap = box(867, 849, 1491, 954, "小猫~肉丸熟了哦~")
    cap.features["hits"] = 1.0  # first sighting
    assert s.score([cap], video, None, video_known=True) is None
    assert s.pending_text == "小猫~肉丸熟了哦~"  # the translator can start already
    cap2 = box(867, 849, 1491, 954, "小猫~肉丸熟了哦~")
    cap2.features["hits"] = 2.0
    assert s.score([cap2], video, None, video_known=True) is not None


def test_box_is_only_cut_on_a_side_where_english_was_read():
    """Glyphs the recogniser skipped at the end of a caption ("……)") must stay covered."""
    from types import SimpleNamespace

    from subtrans.ocr import OcrEngine

    def run(raw):
        chars = [c for c in raw if not c.isspace()]
        info = SimpleNamespace(words=[chars], word_cols=[[6 * k + 3 for k in range(len(chars))]], line_txt_len=200.0)
        b = box(100, 500, 1100, 600, raw)
        OcrEngine._trim_mixed(b, raw, info, np.zeros((100, 1000, 3), np.uint8))
        return b

    left = run("Lsovethinn A个熟女只会是这种下场")  # English before the caption only
    assert left.x0 > 150 and left.x1 == pytest.approx(1100)
    inner = run("啊，迷选香别这样，le好痒哦")  # English only inside: nothing to cut
    assert inner.x0 == pytest.approx(100) and inner.x1 == pytest.approx(1100)
    assert inner.text == "啊，迷选香别这样， 好痒哦"


def test_caption_area_takes_in_its_unread_trailing_punctuation():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    cap = box(324, 1060, 1241, 1152, "不，阿米娅，你太天真了")
    dots = box(1251, 1086, 1401, 1123, "")  # "……)" detected on its own, read as nothing
    far = box(1803, 1091, 2101, 1128, "")  # something empty much further along the row
    pick = s.score([cap, dots, far], video, None, video_known=True)
    assert pick.text == "不，阿米娅，你太天真了" and pick.rect == (324, 1060, 1401, 1152)


# ---------------------------------------------------- video area from scene cuts
def _page_with_video(video_val: int, page_val: int = 235, frame=(1080, 1920)) -> np.ndarray:
    img = np.full((*frame, 3), page_val, np.uint8)
    img[200:200 + 675, 150:150 + 1200] = video_val  # a 16:9 player left of centre
    return img


def test_scene_cuts_give_the_video_area_when_little_moves():
    from subtrans.framediff import FrameDiff

    fd = FrameDiff()
    stills = [40, 40, 40, 180, 180, 180, 90, 90]  # still images with two cuts, nothing else moves
    rects = []
    for v in stills:
        fd.update_motion(fd.small(_page_with_video(v)))
        rects.append(fd.video_rect())
    assert rects[3] is None  # one cut isn't enough (could be a window popping up)
    x0, y0, x1, y1 = rects[-1]
    assert abs(x0 - 150) < 20 and abs(y0 - 200) < 20 and abs(x1 - 1350) < 20 and abs(y1 - 875) < 20


def test_whole_screen_change_is_not_a_scene_cut():
    from subtrans.framediff import FrameDiff

    fd = FrameDiff()
    for v in (40, 200, 40, 200, 40, 200):  # e.g. switching windows, or a fullscreen video
        fd.update_motion(fd.small(np.full((1080, 1920, 3), v, np.uint8)))
    assert fd._cut_rect() is None


def test_after_a_window_switch_one_cut_where_the_video_was_brings_it_back():
    from subtrans.framediff import FrameDiff

    fd = FrameDiff()
    for v in (40, 180, 180, 90):
        fd.update_motion(fd.small(_page_with_video(v)))
    assert fd.video_rect() is not None
    fd.reset_motion()  # the screen layout changed (another window was in front)
    for v in (90, 30):  # back on the video page: a single cut
        fd.update_motion(fd.small(_page_with_video(v)))
    assert fd.video_rect() is not None


def test_switching_back_to_the_video_page_restores_its_video_area():
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    eng = SubtitleEngine(Config(), ocr=None)
    eng.diff.small(np.zeros((1080, 1920, 3), np.uint8))  # sets the frame size / scale
    for t in (0.0, 0.4):
        page = [box(100, 60 * k, 400, 60 * k + 40, f"页面文字{k}") for k in range(12)]
        eng.tracker.associate(page, FRAME, t)
        eng.tracker.update(page, t)
    eng.diff.restore((150, 200, 1350, 875))  # video area known on the page
    chat = [box(900, 30 + 70 * k, 1500, 30 + 70 * k + 30, f"别的窗口{k}") for k in range(12)]
    assert eng._check_layout(chat) is True  # another window in front
    assert eng.diff.video_rect() is None
    eng.tracker.associate(chat, FRAME, 0.8)
    eng.tracker.update(chat, 0.8)
    page2 = [box(100, 60 * k, 400, 60 * k + 40, f"页面文字{k}") for k in range(12)]
    assert eng._check_layout(page2) is True  # back to the page after one scan of the other window
    x0, y0, x1, y1 = eng.diff.video_rect()
    assert abs(x0 - 150) < 10 and abs(y1 - 875) < 10


def test_fast_danmaku_in_fullscreen_is_not_a_layout_change():
    """In a fullscreen video with heavy danmaku and little other text, danmaku moving more than a
    third of its length between scans never lines up with itself, which looked like a new screen
    layout on every scan; the reset each time kept every subtitle from being confirmed."""
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    eng = SubtitleEngine(Config(), ocr=None)
    for k in range(6):  # 160 px per 0.55 s scan: crosses a 1920 px screen in about 7 s
        boxes = [box(60, 1040, 200, 1065, "静态界面0"), box(260, 1040, 400, 1065, "静态界面1"),
                 box(660, 930, 1260, 980, "我们明天早上八点见面吧")]
        boxes += [box(1500 - 160 * k - 37 * r, 40 + 45 * r, 1800 - 160 * k - 37 * r, 72 + 45 * r, f"弹幕{r}哈哈哈")
                  for r in range(12)]
        assert eng._check_layout(boxes) is False, k
        eng.tracker.associate(boxes, FRAME, 0.55 * k)
        eng.tracker.update(boxes, 0.55 * k)
    other_window = [box(900, 30 + 70 * k, 1500, 30 + 70 * k + 30, f"别的窗口{k}") for k in range(12)]
    assert eng._check_layout(other_window) is True  # leaving the video is still noticed


def test_lone_exclamation_is_a_caption_but_other_single_characters_are_not():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 310.0, 1537.0, 1100.0)
    main = box(490, 573, 931, 698, "刚才那是")
    hmm = box(1169, 698, 1315, 832, "唔")  # "唔……" beside the speaker, read without the dots
    for b in (main, hmm):
        b.features["slot_distinct"] = 2.0
    picks = s.score_all([main, hmm], video, None, video_known=True)
    assert sorted(p.text for p in picks) == ["刚才那是", "唔"]
    sign = box(1169, 698, 1315, 832, "撤")  # one character that isn't an exclamation
    small = box(1169, 698, 1215, 730, "嗯")  # an exclamation, but small
    for b in (sign, small):
        b.features["slot_distinct"] = 2.0
    assert [p.text for p in Scorer(HeuristicsCfg()).score_all([main, sign, small], video, None, video_known=True)] == ["刚才那是"]


def test_version_is_readable_from_disk():
    import subtrans
    from subtrans.version import _RE, VERSION, version_on_disk

    assert subtrans.__version__ == VERSION == version_on_disk()
    assert _RE.search('x = 1\nVERSION = "2.3.4"\n').group(1) == "2.3.4"


def test_without_danmaku_captions_count_on_first_sight():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 310.0, 1537.0, 1100.0)
    cap = box(152, 454, 804, 595, "早上好，博士")  # off-centre caption, first sighting
    cap.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert s.score_all([cap], video, None, video_known=True) == []  # normally: wait for a second look
    cap2 = box(152, 454, 804, 595, "早上好，博士")
    cap2.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert [p.text for p in s.score_all([cap2], video, None, video_known=True, quick=True)] == ["早上好，博士"]


def test_quick_mode_needs_a_quiet_stretch_and_ends_with_danmaku():
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    eng = SubtitleEngine(Config(), ocr=None)
    assert eng._quick(0.0) is False  # just started
    assert eng._quick(10.0) is False
    assert eng._quick(20.5) is True  # 20 s without moving text
    eng._danmaku_t = 25.0  # danmaku seen
    assert eng._quick(30.0) is False and eng._quick(45.5) is True
    eng.reset()  # new capture area: start over
    assert eng._quick(50.0) is False


def test_danmaku_setting_and_what_counts_as_danmaku():
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    cfg = Config()
    eng = SubtitleEngine(cfg, ocr=None)
    cfg.heuristics.danmaku = "off"  # the user says there's none: quick from the start
    assert eng._quick(0.0) is True
    cfg.heuristics.danmaku = "on"  # always wait
    assert eng._quick(100.0) is False
    cfg.heuristics.danmaku = "auto"
    # one slide now and then (a watermark glitch) isn't danmaku...
    eng._watch_since = 0.0
    eng.tracker.slides.extend([26.0, 50.5])
    eng._note_danmaku(51.0)
    assert eng._quick(51.0) is True
    # ...text that keeps sliding is
    eng.tracker.slides.extend([60.0, 60.4, 61.2])
    eng._note_danmaku(61.2)
    assert eng._quick(62.0) is False


def test_quick_mode_still_waits_in_the_watermark_corners():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    wm = box(1300, 442, 1525, 505, "初维开出")  # watermark + logo misread once, top-right
    wm.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert s.score_all([wm], video, None, video_known=True, quick=True) == []


def test_no_early_translation_for_a_line_already_shown():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 310.0, 1537.0, 1100.0)
    l1 = box(200, 450, 1100, 540, "凯尔希医生说鉴于博士之前的行为，")
    l2 = box(200, 545, 1000, 635, "需要禁足一天，期间就由我来监督")
    for b in (l1, l2):
        b.features.update({"hits": 1.0, "slot_distinct": 2.0})
    picks = s.score_all([l1, l2], video, None, video_known=True, quick=True)
    assert picks and "需要禁足一天" in picks[0].text  # both lines shown at once
    assert s.pending_text is None  # no separate translation of line 1


def test_quick_mode_waits_for_a_line_still_fading_in():
    s = Scorer(HeuristicsCfg())
    video = (133.0, 430.0, 1543.0, 1226.0)
    left = box(677, 1090, 1033, 1185, "不要说这")  # the middle of the line isn't visible yet
    right = box(1237, 1088, 1429, 1189, "的话！")
    for b in (left, right):
        b.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert s.score_all([left, right], video, None, video_known=True, quick=True) == []
    whole = box(507, 1057, 1422, 1147, "不……不要说这么恐怖的话！")
    whole.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert [p.text for p in s.score_all([whole], video, None, video_known=True, quick=True)] == ["不……不要说这么恐怖的话！"]


def test_quick_mode_waits_for_an_unsure_reading():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 423.0, 1536.0, 1212.0)
    fading = box(290, 969, 1411, 1121, "(恒那是爱物的思线！》", score=0.76)  # "(但那是废物的思维！)" fading in
    fading.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert s.score_all([fading], video, None, video_known=True, quick=True) == []
    clear = box(322, 963, 1348, 1105, "(但那是废物的思维！)", score=0.94)
    clear.features.update({"hits": 1.0, "slot_distinct": 2.0})
    assert [p.text for p in s.score_all([clear], video, None, video_known=True, quick=True)] == ["(但那是废物的思维！)"]


def test_line_still_fading_in_is_not_joined_to_the_caption():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 423.0, 1536.0, 1212.0)
    l1 = box(166, 1028, 538, 1101, "哈，尽管问吧，")
    l2 = box(157, 1091, 1113, 1175, "博士，虽然我可能在其他领域不如您")
    l3a = box(166, 1164, 580, 1217, "但是作为一个阿")  # line 3 caught half drawn
    l3b = box(750, 1169, 1039, 1219, "我对大海的")
    for b in (l1, l2, l3a, l3b):
        b.features.update({"hits": 1.0, "slot_distinct": 2.0})
    picks = s.score_all([l1, l2, l3a, l3b], video, None, video_known=True, quick=True)
    assert [p.text for p in picks] == ["哈，尽管问吧， 博士，虽然我可能在其他领域不如您"]


def test_fuller_reading_replaces_a_line_just_shown():
    st = SubtitleState(SubtitleCfg())
    early = "哈，尽管问吧， 博士，虽然我可能在其他领域不如您 但是作为一个阿我对大海的"
    full = "哈，尽管问吧， 博士，虽然我可能在其他领域不如您， 但是作为一个阿戈尔，我对大海的认知可不比您少"
    assert st.update(early, 0.0, (157, 1028, 1113, 1219)) == early
    assert st.update(full, 0.4, (159, 962, 1460, 1177)) == full
    assert st.update(early, 0.8, (157, 1028, 1113, 1219)) is None  # a shorter reading again: same line


def test_line_cut_by_the_video_crop_is_joined_with_the_page_pass():
    from subtrans.engine import _join_cut_lines

    crop = (399, 600, 1280, 1240)  # the video area guessed too small: it cuts through a caption
    cut = box(399, 627, 1233, 718)  # "足一天，期间就由我来监督" (should start "需要禁")
    inside = box(600, 900, 900, 960)
    outer = [box(138, 622, 1236, 722),  # the whole line, from the small copy of the screen
             box(610, 895, 905, 965),  # inside the crop: the crop pass has it already
             box(1700, 300, 2000, 340)]  # page text beside the player
    kept = _join_cut_lines([cut, inside], outer, crop, 2256, 1504)
    assert cut.rect[0] == 138 and cut.rect[2] == 1233
    assert inside.rect == (600, 900, 900, 960)
    assert kept == [outer[2]]


def test_watermark_stays_excluded_when_danmaku_makes_its_box_tall():
    s = Scorer(HeuristicsCfg())
    video = (126.0, 423.0, 1536.0, 1212.0)
    for _ in range(3):  # the channel watermark, small, in the top-right corner
        wm = box(1305, 460, 1396, 493, "初维开")
        wm.features.update({"hits": 5.0, "slot_distinct": 1.0})
        assert s.score_all([wm], video, None, video_known=True) == []
        assert "corner" in wm.flags
    # a danmaku line crossing it: the box comes out caption-sized, right under the last caption
    def tall():
        b = box(1295, 439, 1513, 502, "初维开")
        b.features.update({"hits": 2.0, "slot_distinct": 20.0})
        return b

    assert s.score_all([tall()], video, None, video_known=True) == []
    # without having seen the watermark first, that box would pass for an off-centre caption
    assert [p.text for p in Scorer(HeuristicsCfg()).score_all([tall()], video, None, video_known=True)] == ["初维开"]
    # a real caption in that corner still counts
    cap = box(1127, 543, 1448, 666, "嘿嘿嘿")
    cap.features.update({"hits": 3.0, "slot_distinct": 3.0})
    assert [p.text for p in s.score_all([cap], video, None, video_known=True)] == ["嘿嘿嘿"]


def test_page_seen_before_is_recognised_across_search_scales():
    from subtrans.engine import _same_layout

    # remembered from the small copy of the screen: words joined into lines, small text missed
    old = [(100, 100, 400, 130), (100, 200, 400, 230), (1700, 300, 2000, 340)]
    # found again at full size: the same lines split into words, plus small text
    now = [(100, 100, 190, 130), (200, 100, 290, 130), (300, 100, 400, 130), (100, 200, 400, 230),
           (1700, 300, 2000, 340), (50, 1400, 90, 1420), (1500, 1400, 1540, 1420)]
    assert _same_layout(now, old)
    other = [(600, 600, 900, 640), (600, 700, 900, 740), (50, 50, 300, 80)]  # a different window
    assert not _same_layout(other, old)


# ------------------------------------------------------------------ 1.9.0 scanning speed
def test_short_caption_change_on_a_still_scene_is_scanned_right_away():
    """The 320 px change check missed a short line of small captions changing on a still scene
    (你好 -> 再见 at 3% of a 1920x1080 screen), so the new line waited up to 2 s for a scan."""
    from PIL import Image, ImageDraw, ImageFont

    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 32)

    def frame(text):
        img = Image.new("RGB", (1920, 1080), (90, 90, 90))
        d = ImageDraw.Draw(img)
        d.text(((1920 - d.textlength(text, font=font)) / 2, 918), text, font=font, fill=(255, 255, 255),
               stroke_width=2, stroke_fill=(0, 0, 0))
        return np.array(img)[:, :, ::-1].copy()

    class NoText:
        two_stage_available = True
        last_timings: dict = {}

        def detect(self, frame):
            return []

        def recognize(self, frame, boxes):
            pass

    eng = SubtitleEngine(Config(), NoText())
    assert eng.process(frame("你好"), t=0.0).ocr_ran
    assert not eng.process(frame("你好"), t=0.3).ocr_ran  # nothing changed: no scan
    assert not eng.diff.changed_since_ocr(eng.diff.small(frame("再见")))  # too small for the 320 px copy
    assert eng.process(frame("再见"), t=0.6).ocr_ran


def test_full_width_video_is_searched_in_one_pass():
    """Fullscreen (or a player as wide as the screen): the crop around the video was searched at
    the same scale as the whole screen anyway, and the extra pass over a small copy of the screen
    cost ~70 ms a scan."""
    from subtrans.config import Config
    from subtrans.engine import SubtitleEngine

    class Recorder:
        two_stage_available = True
        last_timings: dict = {}

        def __init__(self):
            self.shapes = []

        def detect(self, frame):
            self.shapes.append(frame.shape[:2])
            return []

    ocr = Recorder()
    eng = SubtitleEngine(Config(), ocr)
    f = np.zeros((1504, 2256, 3), np.uint8)
    eng._detect(f, (0, 117, 2256, 1386))  # a 16:9 video fullscreen on a 3:2 laptop screen
    assert ocr.shapes == [(1504, 2256)]
    ocr.shapes.clear()
    eng._detect(f, (100, 200, 1500, 990))  # a player on the page: the crop, then the small copy
    assert len(ocr.shapes) == 2 and ocr.shapes[0] != (1504, 2256)
