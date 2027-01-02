"""Cheap frame-change detection and video-area estimation.

* ``changed_since_ocr``: compares a tiny grayscale copy of the frame with the one
  from the last OCR pass, so unchanged screens (paused video, idle page) skip OCR.
* ``video_rect``: an exponential moving "motion heatmap" of consecutive frames.
  The largest region that *keeps* moving is almost always the video player, which
  gives the subtitle position priors a better reference than the whole screen when
  the browser isn't fullscreen. One-off changes (a window popping up, a page
  scroll) are deliberately too short-lived to count, and the estimate only jumps
  to a different area after that area has been stable for several ticks.
* Scene cuts: animations often hold still images for seconds, so outside the moving
  parts the heatmap never warms up. But a cut changes the whole video at once while
  the page around it stays still, which outlines the player exactly. Several cuts
  that agree on the same rectangle give the video area even when little moves.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def _within(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] >= b[0] - 2 and a[1] >= b[1] - 2 and a[2] <= b[2] + 2 and a[3] <= b[3] + 2


class FrameDiff:
    def __init__(self, target_width: int = 320, pixel_threshold: int = 25, mean_threshold: float = 1.0,
                 frac_threshold: float = 0.0005, heat_alpha: float = 0.05, heat_on: float = 0.12,
                 min_area_frac: float = 0.06, min_updates: int = 6, switch_after: int = 5) -> None:
        # heat_on > 2 * heat_alpha: a pixel must change on several ticks within roughly the
        # last 1/heat_alpha ticks; a window appearing and disappearing (2 changes) never qualifies.
        self.target_width = target_width
        self.pixel_threshold = pixel_threshold
        self.mean_threshold = mean_threshold
        self.frac_threshold = frac_threshold
        self.heat_alpha = heat_alpha
        self.heat_on = heat_on
        self.min_area_frac = min_area_frac
        self.min_updates = min_updates
        self.switch_after = switch_after
        self.reset()

    def reset(self) -> None:
        self._ocr_ref: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._prev_t = 0.0
        self._heat: np.ndarray | None = None
        self._updates = 0
        self._scale = 1.0
        self._full_shape: tuple[int, int] | None = None
        self._rect: tuple[int, int, int, int] | None = None
        self._pending: tuple[int, int, int, int] | None = None
        self._pending_n = 0
        self._missing_n = 0
        self._still = False  # next to nothing changed in the latest update
        self._evaluated_at = -1
        self._cuts: deque = deque(maxlen=12)  # (rect in small px, update number, changed back)
        self._hint: tuple[int, int, int, int] | None = None  # where scene cuts last put the video
        self._before_cut: np.ndarray | None = None  # the frame before the last cut
        self._outside_n = 0
        self._outside_seen: np.ndarray | None = None  # where the picture changed since the last cut

    def reset_motion(self) -> None:
        """Forget the motion history and video-area estimate (keeps the OCR reference frame)."""
        self._heat = None
        self._updates = 0
        self._rect = None
        self._pending, self._pending_n = None, 0
        self._missing_n = 0
        self._evaluated_at = -1
        self._cuts = deque(maxlen=12)
        self._before_cut, self._outside_n, self._outside_seen = None, 0, None

    def small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if self._full_shape != (h, w):
            self.reset()
            self._full_shape = (h, w)
        self._scale = w / self.target_width if w > self.target_width else 1.0
        sw, sh = max(1, int(w / self._scale)), max(1, int(h / self._scale))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    def _changed(self, a: np.ndarray, b: np.ndarray) -> bool:
        d = cv2.absdiff(a, b)
        if float(d.mean()) >= self.mean_threshold:
            return True
        return float((d > self.pixel_threshold).mean()) >= self.frac_threshold

    def changed_since_ocr(self, small: np.ndarray) -> bool:
        if self._ocr_ref is None or self._ocr_ref.shape != small.shape:
            return True
        return self._changed(small, self._ocr_ref)

    def mark_ocr(self, small: np.ndarray) -> None:
        self._ocr_ref = small

    MOTION_EVERY_S = 0.35  # every count of updates here was set for scans about 0.4 s apart

    STILL_FRAC = 0.005  # of the screen: a clock, a cursor or a spinner may move on a still one

    def update_motion(self, small: np.ndarray, t: float | None = None) -> None:
        """``t``: when the frame was grabbed. Of frames closer together than MOTION_EVERY_S only some are
        used: from one to the next hardly anything has moved in a slow scene, and the area came out too
        small. (Unchanged screens are looked at every 0.1 s with a short interval.)"""
        if t is not None and self._prev is not None and self._prev.shape == small.shape:
            if 0 <= t - self._prev_t < self.MOTION_EVERY_S:
                return
        self._prev_t = t if t is not None else 0.0
        if self._prev is not None and self._prev.shape == small.shape:
            moving = (cv2.absdiff(small, self._prev) > 8).astype(np.float32)
            if self._heat is None:
                self._heat = moving * self.heat_alpha
            else:
                cv2.accumulateWeighted(moving, self._heat, self.heat_alpha)
            self._updates += 1
            self._still = float(moving.mean()) <= self.STILL_FRAC
            self._note_cut(moving, small)
            self._check_cuts(moving)
        self._prev = small

    # Scene cuts: how big a change must be, and how many must agree on one rectangle.
    CUT_MIN_FRAC, CUT_MAX_FRAC = 0.12, 0.75  # of the screen (a fullscreen video is left to the heatmap)
    CUTS_NEEDED = 2  # agreeing cuts, at least CUT_MIN_GAP updates apart
    CUT_MIN_GAP = 2
    CUT_MAX_OUTSIDE = 0.04  # share of pixels outside the rectangle allowed to change (toasts, clocks)
    CUT_MAX_AGE = 150  # motion updates (about a minute)

    CUTS_OUTSIDE = 5  # changes outside the rectangle (one of most of it counts for two)...
    CUTS_AROUND = 0.25  # ...that together cover this much of each side: the video isn't just there any more

    def _check_cuts(self, moving: np.ndarray) -> None:
        """Start over when the video is evidently larger now: several changes outside the rectangle its
        scene cuts agreed on, on every side of it, and no more cuts of it. After going fullscreen the
        windowed player's rectangle was kept for CUT_MAX_AGE, with the captions below it. (A live chat
        beside the player changes all the time too, but on one side. And another window in front for a
        moment is two changes of everything, not three.)"""
        if not self._cuts:
            return
        if self._cuts[-1][1] == self._updates:  # another cut just now
            self._outside_n, self._outside_seen = 0, None
            return
        x0, y0, x1, y1 = self._cuts[-1][0]
        outside = float(moving.sum()) - float(moving[y0:y1, x0:x1].sum())
        outside /= max(1, moving.size - (x1 - x0) * (y1 - y0))
        if outside > self.CUT_MAX_OUTSIDE:
            self._outside_n += 2 if outside > 0.4 else 1
            seen = self._outside_seen
            self._outside_seen = seen = moving.copy() if seen is None or seen.shape != moving.shape else np.maximum(seen, moving)
            if self._outside_n < self.CUTS_OUTSIDE:
                return
            h, w = moving.shape
            sides = [s for s, room in ((seen[:y0, x0:x1], y0 / h), (seen[y1:, x0:x1], (h - y1) / h),
                                       (seen[y0:y1, :x0], x0 / w), (seen[y0:y1, x1:], (w - x1) / w)) if room >= 0.03]
            if len(sides) >= 2 and all(float(s.mean()) >= self.CUTS_AROUND for s in sides):
                # (One more cut of that rectangle still brings it back, see _hint.)
                self._cuts.clear()
                self._heat = 2 * self.heat_on * seen  # go by what changed since, not by the old place
                self._rect, self._pending, self._pending_n = None, None, 0
                self._outside_n, self._outside_seen = 0, None

    def _note_cut(self, moving: np.ndarray, small: np.ndarray) -> None:
        """Remember a change that fills a video-shaped rectangle while nothing outside it moves."""
        if float(moving.mean()) < 0.5 * self.CUT_MIN_FRAC:
            return
        cols = np.flatnonzero(moving.mean(axis=0) > 0.3)
        rows = np.flatnonzero(moving.mean(axis=1) > 0.3)
        if len(cols) < 2 or len(rows) < 2:
            return
        x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
        w, h = x1 - x0, y1 - y0
        area = w * h
        if not (self.CUT_MIN_FRAC <= area / moving.size <= self.CUT_MAX_FRAC and 1.2 <= w / h <= 2.4):
            return
        inside = float(moving[y0:y1, x0:x1].sum())
        outside = (float(moving.sum()) - inside) / max(1, moving.size - area)
        if inside / area < 0.5 or outside > self.CUT_MAX_OUTSIDE:
            return
        # Back to the picture from before the last cut: that was a dialog or a menu over a still picture,
        # opened and closed again (or two shots taking turns, which goes on).
        back = (self._before_cut is not None and self._before_cut.shape == small.shape
                and float((cv2.absdiff(small, self._before_cut)[y0:y1, x0:x1] > 8).mean()) < 0.1)
        self._cuts.append(((x0, y0, x1, y1), self._updates, back))
        self._before_cut = self._prev

    def _cut_rect(self) -> tuple[int, int, int, int] | None:
        """The rectangle that the latest scene cuts agree on (small px), or None. Two cuts a
        moment apart are enough, or one where the video was before a window switch."""
        recent = [c for c in self._cuts if self._updates - c[1] <= self.CUT_MAX_AGE]
        if not recent:
            return None
        last = recent[-1][0]
        agree = [c for c in recent if _iou(c[0], last) >= 0.8]
        hinted = self._hint is not None and _iou(last, self._hint) >= 0.8
        spread = agree[-1][1] - agree[0][1]
        n_back = sum(1 for c in agree if c[2])
        if not hinted and (len(agree) - n_back + n_back // 3 < self.CUTS_NEEDED or spread < self.CUT_MIN_GAP):
            return None
        rects = [c[0] for c in agree] + ([self._hint] if hinted else [])
        rect = tuple(int(np.median([r[k] for r in rects])) for k in range(4))
        self._hint = rect
        return rect

    # ----------------------------------------------------------- video area
    def _raw_rect(self) -> tuple[int, int, int, int] | None:
        """Video area from the current heatmap, in heatmap (small) pixels."""
        if self._heat is None or self._updates < self.min_updates:
            return None
        mask = (self._heat > self.heat_on).astype(np.uint8)
        k = max(3, mask.shape[1] // 40)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, _ = stats[i]
        # use the component's bounding box area (a video with a static middle is still a video)
        if (w * h) < self.min_area_frac * mask.size:
            return None
        x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
        # Motion is often patchy (danmaku band, a moving object, the subtitle line itself):
        # absorb other moving regions that sit in the same column, within a 16:9 height.
        reach = w * 9 / 16
        for j in range(1, n):
            if j == i:
                continue
            xj, yj, wj, hj, aj = (int(v) for v in stats[j])
            if aj < 0.003 * mask.size:
                continue
            overlap = min(x1, xj + wj) - max(x0, xj)
            if overlap >= 0.5 * min(x1 - x0, wj) and yj < y1 + reach and yj + hj > y0 - reach:
                x0, y0, x1, y1 = min(x0, xj), min(y0, yj), max(x1, xj + wj), max(y1, yj + hj)
        # Still flatter than 16:9? The static part is usually the bottom (where subtitles sit).
        target_h = (x1 - x0) * 9 / 16
        if y1 - y0 < 0.9 * target_h:
            y1 = min(mask.shape[0], int(y0 + target_h))
        return x0, y0, x1, y1

    def restore(self, rect: tuple[int, int, int, int]) -> None:
        """Put back a video area (full-frame pixels), e.g. after switching back to a page."""
        s = self._scale or 1.0
        r = (int(rect[0] / s), int(rect[1] / s), int(rect[2] / s), int(rect[3] / s))
        self._rect, self._hint = r, r
        self._pending, self._pending_n, self._missing_n = None, 0, 0

    def video_rect(self) -> tuple[int, int, int, int] | None:
        """Estimated video area in full-frame pixels (x0, y0, x1, y1), or None.
        Safe to call repeatedly: the estimate only advances once per motion update."""
        if self._updates != getattr(self, "_evaluated_at", -1):
            self._evaluated_at = self._updates
            self._advance()
        if self._rect is None or self._full_shape is None:
            return None
        s = self._scale
        fh, fw = self._full_shape
        x0, y0, x1, y1 = self._rect
        return (int(x0 * s), int(y0 * s), min(fw, int(x1 * s)), min(fh, int(y1 * s)))

    def _advance(self) -> None:
        # agreeing scene cuts outline the player exactly; otherwise use where it keeps moving
        cut = self._cut_rect()
        if cut is not None:
            self._rect, self._pending, self._pending_n, self._missing_n = cut, None, 0, 0
            return
        raw = self._raw_rect()
        if raw is None:
            # keep the last estimate through short lulls (paused video, dark scene)
            self._missing_n += 1
            if self._missing_n > 75:  # ~30 s at the default interval
                self._rect = None
        else:
            self._missing_n = 0
            if self._still and self._rect is not None and _within(raw, self._rect):
                return  # a paused video is where it was: the map only fades, first where the least moved
            if self._rect is None or _iou(raw, self._rect) >= 0.7:
                self._rect = raw  # first estimate, or a small adjustment
                self._pending, self._pending_n = None, 0
            else:
                # a different area: only switch once it has been stable for a while
                if self._pending is not None and _iou(raw, self._pending) >= 0.7:
                    self._pending_n += 1
                else:
                    self._pending, self._pending_n = raw, 1
                if self._pending_n >= self.switch_after:
                    self._rect, self._pending, self._pending_n = raw, None, 0
