"""Regressions for 1.11.0: scans close together, and the review of the windows, overlay, Settings and tray menu.
No network, nothing that writes the real state.json."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from subtrans.config import OverlayCfg, load_config
from subtrans.framediff import FrameDiff
from test_review_1_10 import controller, qapp, scene_engine, window  # noqa: F401 - fixtures


# ------------------------------------------------------------------ scans close together
@pytest.mark.parametrize("every", [0.08, 0.12, 0.2, 0.25, 0.4])
def test_danmaku_is_recognised_however_close_together_the_scans_are(monkeypatch, every):
    """A long one still overlaps itself at the next scan, so it keeps its track and that is its second look.
    Whether it had moved was only judged over 0.3 s or more: scans took longer than that before 1.10.0."""
    eng, scan = scene_engine(monkeypatch)
    text, ch = "这个角色真的太可爱了吧啊啊啊啊", 32
    speed = (1280 + ch * len(text)) / 8.0
    for k in range(int(5 / every)):
        x = 1300 - ch * len(text) - speed * every * k  # already all in view when first seen
        if x > 110:
            assert scan(every * k, (x, 640, x + ch * len(text), 676, text)) == [], k


@pytest.mark.parametrize("every", [0.1, 0.2, 0.4])
@pytest.mark.parametrize("speed", [60, 80])
def test_slow_danmaku_is_recognised_however_close_together_the_scans_are(monkeypatch, every, speed):
    """From one scan to the next it moves less than a caption's box wobbles: only from further back it shows."""
    eng, scan = scene_engine(monkeypatch)
    text, ch = "这个角色真的太可爱了吧啊啊啊啊", 32
    scans = range(int(6 / every))
    shown = [k for k in scans for x in [1300 - ch * len(text) - speed * every * k]
             if scan(every * k, (x, 640, x + ch * len(text), 676, text))]
    assert len(shown) < 0.15 * len(scans), (len(shown), len(scans))


@pytest.mark.parametrize("every", [0.11, 0.2, 0.28])
@pytest.mark.parametrize("phase", [0.2, 0.5, 0.8])
def test_danmaku_coming_in_is_not_shown_by_its_first_characters(monkeypatch, every, phase):
    """Close together, the first scan catches one character, too little to know the line again by: the next
    one confirmed it, longer and further to the left, as a caption."""
    eng, scan = scene_engine(monkeypatch)
    text, ch, speed, right = "前方高能预警非战斗人员请撤离", 39, 255, 1380  # the edge of the video
    shown = []
    for k in range(int(3 / every)):
        x = right - ch * (1 + phase) - speed * every * k
        seen = text[:max(1, min(len(text), round((right - x) / ch)))]
        shown += scan(every * k, (x, 260, min(right, x + ch * len(text)), 315, seen))
    assert not shown


def test_a_caption_that_reaches_the_edge_is_shown_at_the_second_look(monkeypatch):
    eng, scan = scene_engine(monkeypatch)
    shown = [bool(scan(0.2 * k, (1060 + k % 2 * 3, 260, 1380, 315, "前方高能预警非战"))) for k in range(4)]
    assert shown[1:] == [True] * 3


def test_a_caption_whose_box_wobbles_is_still_shown_with_scans_close_together(monkeypatch):
    eng, scan = scene_engine(monkeypatch)
    rnd = np.random.default_rng(1)
    shown = []
    for k in range(20):
        a, b = rnd.integers(-4, 5, 2)
        shown.append(scan(0.2 * k, (500 + a, 740, 900 + b, 780, "我不知道该怎么办")))
    assert all(p == ["我不知道该怎么办"] for p in shown[1:])


def slow_pan(every: float, seconds: float):
    """The video area found in a slowly panning fullscreen picture, scanned every ``every`` s."""
    import cv2

    big = cv2.resize(np.random.default_rng(4).integers(20, 170, (8, 12, 3), np.uint8), (1480, 920), interpolation=cv2.INTER_CUBIC)
    d, t, seen = FrameDiff(), 0.0, []
    while t < seconds:
        x, y = int(100 + 95 * np.sin(t * 0.7)), int(100 + 95 * np.cos(t * 0.5))
        d.update_motion(d.small(big[y:y + 720, x:x + 1280]), t)
        r = d.video_rect()
        if t > seconds / 2:
            seen.append(0.0 if r is None else (r[2] - r[0]) * (r[3] - r[1]) / (1280 * 720))
        t += every
    return float(np.mean(seen))


def test_the_video_area_does_not_depend_on_how_often_the_screen_is_scanned():
    """It was learnt from one scan to the next. Closer together, less has moved from one to the next, so the
    area came out too small, and captions outside it were missed."""
    often, normally = slow_pan(0.1, 30), slow_pan(0.4, 30)
    assert normally > 0.8 and often > 0.9 * normally, (often, normally)


def test_what_scene_cuts_said_is_kept_as_long_whatever_the_interval():
    """150 updates were a minute at the default interval, and 15 s of a still picture at 0.1 s."""
    d = FrameDiff()
    page = np.full((720, 1280, 3), 245, np.uint8)

    def frame(shade):
        f = page.copy()
        f[60:510, 100:900] = shade
        return f

    t = 0.0
    for shade in (30, 120, 60):  # three shots of a video in a window
        for _ in range(30):
            d.update_motion(d.small(frame(shade)), t)
            d.video_rect()
            t += 0.1
    first = d.video_rect()
    assert first is not None and abs(first[0] - 100) < 10 and abs(first[3] - 510) < 10
    for _ in range(400):  # 40 s of the last one
        d.update_motion(d.small(frame(60)), t)
        d.video_rect()
        t += 0.1
    assert d._cut_rect() is not None
