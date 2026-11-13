"""End-to-end on generated frames with the real OCR model (takes ~10 s)."""
from __future__ import annotations

import pytest

from subtrans.config import load_config
from subtrans.engine import SubtitleEngine, SubtitleState
from subtrans.samples import make_sequence


@pytest.fixture(scope="module")
def engine():
    from subtrans.ocr import OcrEngine

    cfg = load_config(use_state=False)
    ocr = OcrEngine()
    ocr.warmup()
    return SubtitleEngine(cfg, ocr), cfg


@pytest.mark.parametrize("debug", [False, True])
def test_sequence_picks_subtitles(engine, debug):
    eng, cfg = engine
    eng.reset()
    seq = make_sequence(n=18, dt=0.5, gap_frames=(12,))
    state = SubtitleState(cfg.subtitle)
    emitted = []
    for fr in seq:
        res = eng.process(fr.image, t=fr.t, debug=debug)
        chosen = res.pick.text if res.pick else None
        if fr.t == 0:  # confirm_new_boxes: the very first sighting waits one tick
            assert chosen is None
            continue
        assert chosen == fr.subtitle, f"t={fr.t}: chose {chosen!r}, expected {fr.subtitle!r}"
        ev = state.update(chosen, fr.t)
        if ev:
            emitted.append(ev)
        # danmaku must never be the subtitle (checked above) and gets flagged as moving
        if fr.t >= 1.0:
            for b in res.boxes:
                if b.text and b.text in ("前方高能预警", "哈哈哈哈哈哈哈", "这也太好笑了吧"):
                    assert "moving" in b.flags, b.text
    # each subtitle change is emitted once (no jitter re-translations)
    assert emitted == ["我们明天早上八点在学校门口见面吧", "你确定这个计划真的可行吗", "别担心，一切都会好起来的",
                       "我们明天早上八点在学校门口见面吧", "你确定这个计划真的可行吗"]


def test_ocr_threads_sleep_instead_of_spinning(engine):
    from subtrans.ocr import NO_SPIN

    eng, _ = engine
    for model in (eng.ocr.engine.text_det, eng.ocr.engine.text_rec):  # loaded by warmup()
        opts = model.session.session.get_session_options()
        assert opts.get_session_config_entry(NO_SPIN[0]) == NO_SPIN[1]


def test_unchanged_frame_skips_ocr(engine):
    eng, _ = engine
    eng.reset()
    frames = make_sequence(n=2)
    eng.process(frames[0].image, t=0.0)
    first = eng.process(frames[1].image, t=0.5)
    again = eng.process(frames[1].image, t=0.9)
    assert first.ocr_ran and not again.ocr_ran
    assert again.pick is not None and again.pick.text == first.pick.text


@pytest.mark.parametrize("occ", [
    (16, 26, (1500, 120, 2000, 600)),  # window over the recommendation column (cuts titles in half)
    (16, 26, (0, 860, 700, 1080)),  # window over the page text under the player
])
def test_window_popping_up_never_makes_page_text_a_subtitle(engine, occ):
    from rapidfuzz import fuzz

    from subtrans.samples import SUBTITLES

    eng, _ = engine
    eng.reset()
    eng.tracker.clear_memory()
    seq = make_sequence(n=40, dt=0.4, frames_per_sub=8, occluder=occ)
    for fr in seq:
        res = eng.process(fr.image, t=fr.t)
        if res.ocr_ran and res.pick:
            # either a real subtitle or the visible part of one
            assert max(fuzz.partial_ratio(res.pick.text, s) for s in SUBTITLES) >= 90, res.pick.text
