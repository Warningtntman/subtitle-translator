"""Synthetic Bilibili-like screenshots for testing the OCR + subtitle heuristics.

Each frame is a 1920x1080 "browser page" with:
  * a nav bar + video title + right-hand recommendation column (static page text)
  * a player offset left of screen center with moving "video content"
  * a static "bilibili" watermark inside the player
  * danmaku scrolling right-to-left across the top of the player
  * a burnt-in subtitle (white, black outline) bottom-center of the player, changing over time
  * a player control bar with a timestamp
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(r"C:\Windows\Fonts")
FONT_REG = FONT_DIR / "msyh.ttc"
FONT_BOLD = FONT_DIR / "msyhbd.ttc"

W, H = 1920, 1080
PLAYER = (60, 150, 1340, 870)  # x0, y0, x1, y1 (1280x720)

SUBTITLES = [
    "我们明天早上八点在学校门口见面吧",
    "你确定这个计划真的可行吗",
    "别担心，一切都会好起来的",
]
# (text, vertical position as a fraction of player height, x at t=0 relative to player left)
DANMAKU = [
    ("前方高能预警", 0.10, 900),
    ("哈哈哈哈哈哈哈", 0.18, 1150),
    ("这也太好笑了吧", 0.26, 500),
    ("awsl", 0.34, 1250),
]
RECOMMEND = [
    "【4K】城市夜景延时摄影合集",
    "十分钟学会做红烧肉",
    "UP主: 小明同学  12.3万播放",
    "最新游戏实况 第二期",
    "UP主: 游戏达人  8.6万播放",
    "Python 入门教程 全集",
]


@dataclass
class SampleFrame:
    image: np.ndarray  # BGR uint8
    subtitle: str | None
    t: float


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def _centered_text(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font, **kw) -> None:
    w = draw.textlength(text, font=font)
    draw.text((cx - w / 2, y), text, font=font, **kw)


def render_frame(index: int, dt: float = 0.5, frames_per_sub: int = 4, gap_frames: tuple[int, ...] = ()) -> SampleFrame:
    t = index * dt
    img = Image.new("RGB", (W, H), (241, 242, 243))
    d = ImageDraw.Draw(img)
    f_ui = _font(FONT_REG, 20)
    f_title = _font(FONT_BOLD, 28)
    f_rec = _font(FONT_REG, 22)

    # --- nav bar (static UI) ---
    d.rectangle((0, 0, W, 64), fill=(255, 255, 255))
    x = 40
    for item in ["首页", "番剧", "直播", "游戏中心", "会员购", "Search", "登录"]:
        d.text((x, 20), item, font=f_ui, fill=(24, 25, 28))
        x += 40 + int(d.textlength(item, font=f_ui))

    # --- video title (static) ---
    d.text((PLAYER[0], 90), "【中字】测试视频标题 第3集 完整版", font=f_title, fill=(24, 25, 28))

    # --- player with moving "video content" ---
    px0, py0, px1, py1 = PLAYER
    pw, ph = px1 - px0, py1 - py0
    yy, xx = np.mgrid[0:ph, 0:pw]
    phase = t * 1.3
    r = (60 + 40 * np.sin(xx / 140 + phase)).astype(np.uint8)
    g = (70 + 40 * np.sin(yy / 90 - phase * 0.7)).astype(np.uint8)
    b = (90 + 50 * np.cos((xx + yy) / 200 + phase * 0.5)).astype(np.uint8)
    video = Image.fromarray(np.dstack([r, g, b]), "RGB")
    vd = ImageDraw.Draw(video)
    bx = int((t * 180) % (pw + 200)) - 100  # a moving "object"
    vd.ellipse((bx, ph // 3, bx + 160, ph // 3 + 160), fill=(200, 160, 80))
    img.paste(video, (px0, py0))

    # watermark (static, top-right of player)
    f_wm = _font(FONT_BOLD, 26)
    d.text((px1 - 210, py0 + 22), "哔哩哔哩 bilibili", font=f_wm, fill=(225, 225, 225))

    # danmaku (moving right-to-left, ~120 px/s)
    f_dm = _font(FONT_BOLD, 30)
    for text, yfrac, start_x in DANMAKU:
        dx = start_x - int(t * 120)
        y = py0 + int(ph * yfrac)
        d.text((px0 + dx, y), text, font=f_dm, fill=(255, 255, 255), stroke_width=2, stroke_fill=(30, 30, 30))
    # re-paint page outside the player where danmaku spilled over
    d.rectangle((px1, py0, W, py1), fill=(241, 242, 243))

    # subtitle (bottom-center of player)
    sub_idx = index // frames_per_sub
    subtitle = None if index in gap_frames else SUBTITLES[sub_idx % len(SUBTITLES)]
    if subtitle:
        f_sub = _font(FONT_BOLD, 44)
        _centered_text(d, (px0 + px1) // 2, py1 - 110, subtitle, f_sub,
                       fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))

    # control bar (static-ish UI under the video)
    d.rectangle((px0, py1, px1, py1 + 48), fill=(255, 255, 255))
    sec = 754 + int(t)
    d.text((px0 + 20, py1 + 12), f"{sec // 60:02d}:{sec % 60:02d} / 45:00", font=f_ui, fill=(24, 25, 28))
    d.text((px1 - 260, py1 + 12), "1080P 高清   倍速", font=f_ui, fill=(24, 25, 28))
    d.text((px0, py1 + 70), "1234人正在看，已装填 5678 条弹幕", font=f_ui, fill=(97, 102, 109))

    # right-hand recommendation column (static)
    y = 160
    for line in RECOMMEND:
        d.text((1400, y), line, font=f_rec, fill=(24, 25, 28))
        y += 70

    bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    return SampleFrame(image=bgr, subtitle=subtitle, t=t)


def make_sequence(n: int = 12, dt: float = 0.5, frames_per_sub: int = 4, gap_frames: tuple[int, ...] = (),
                  occluder: tuple[int, int, tuple[int, int, int, int]] | None = None) -> list[SampleFrame]:
    """``occluder=(first, last, (x0, y0, x1, y1))`` pastes a plain 'window' over that rect on
    frames first..last, like another app popping up over the page and going away again."""
    frames = [render_frame(i, dt, frames_per_sub, gap_frames) for i in range(n)]
    if occluder:
        first, last, (x0, y0, x1, y1) = occluder
        for fr in frames[first : last + 1]:
            fr.image[y0:y1, x0:x1] = (43, 43, 43)
            fr.image[y0 : y0 + 36, x0:x1] = (32, 32, 32)  # title bar
    return frames
