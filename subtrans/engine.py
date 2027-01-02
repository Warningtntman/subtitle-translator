"""Qt-free core: frame -> (OCR) -> tracked, scored boxes -> subtitle pick.

``SubtitleEngine.process`` is what the background worker calls for every captured
frame; it is also what the demo script and the tests drive with synthetic frames.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .config import Config, LockCfg, SubtitleCfg
from .dedupe import has_cjk, is_fragment, is_same, normalize, shared_share
from .framediff import FrameDiff
from .ocr import OcrEngine, TextBox
from .scoring import Scorer, SubtitlePick
from .tracker import Tracker, iou

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    t: float
    frame_w: int
    frame_h: int
    ocr_ran: bool
    boxes: list[TextBox] = field(default_factory=list)
    pick: SubtitlePick | None = None  # the best caption (picks[0])
    picks: list[SubtitlePick] = field(default_factory=list)  # every caption on screen, best first
    video_rect: tuple[int, int, int, int] | None = None
    ref_rect: tuple[float, float, float, float] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    pending_text: str | None = None  # likely next subtitle, not confirmed yet (for early translation)
    quick: bool = False  # no danmaku seen lately: captions counted on first sight


EDGE_PX = 3  # a box this close to the crop's edge was cut by it


def join_columns(boxes: list[TextBox]) -> list[TextBox]:
    """The text detector often cuts a vertical caption (a column of characters) into pieces, e.g.
    its first character as a square box of its own, which then reads as nothing ("今" + "日的胜负").
    Join a piece stacked right above or below a vertical box, about as wide and lined up with it,
    so the column is read as one line. Boxes come straight from detection (not read yet)."""
    out = list(boxes)
    joined = True
    while joined:
        joined = False
        for a in out:
            if not a.vertical:
                continue
            for b in out:
                if b is a:
                    continue
                overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
                if overlap < 0.7 * min(a.w, b.w) or not 0.75 < b.w / max(a.w, 1.0) < 1.35:
                    continue
                if max(b.y0 - a.y1, a.y0 - b.y1) > 0.4 * a.w:  # gap between them
                    continue
                x0, y0, x1, y1 = min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)
                a.poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
                a.det_score = max(a.det_score, b.det_score)
                out = [o for o in out if o is not b]  # (boxes can't be compared with ==: numpy polygons)
                joined = True
                break
            if joined:
                break
    return out


def _copies(boxes: list[TextBox]) -> list[TextBox]:
    """The boxes as detection found them: reading and scoring fill in and change the ones they get."""
    return [replace(b, poly=b.poly.copy(), flags=set(b.flags), features=dict(b.features)) for b in boxes]


def _same_pixels(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and (a.size == 0 or cv2.norm(a, b, cv2.NORM_INF) == 0)


def _same_layout(rects, old_rects) -> bool:
    """Most of a remembered layout's text boxes are found again, and a fair share of the boxes
    on screen were in it. Box centres are compared rather than overlap, because the page may
    have been searched at another scale then: the small copy of the screen used beside the
    video joins words and lines that a full-size search keeps apart, and misses small text."""
    a = np.asarray(rects, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(old_rects, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return False

    def share(p, q) -> float:
        cx, cy = (p[:, 0] + p[:, 2]) / 2, (p[:, 1] + p[:, 3]) / 2
        inside = ((cx[:, None] >= q[None, :, 0]) & (cx[:, None] <= q[None, :, 2])
                  & (cy[:, None] >= q[None, :, 1]) & (cy[:, None] <= q[None, :, 3]))
        return float(inside.any(axis=1).mean())

    return share(b, a) >= 0.5 and share(a, b) >= 0.3


def _join_cut_lines(inner: list[TextBox], outer: list[TextBox], crop, w: int, h: int) -> list[TextBox]:
    """Merge the two detection passes. ``inner``: boxes found in the crop around the video
    (precise); ``outer``: boxes on the small copy of the whole screen. Returns the outer boxes
    to keep: the ones outside the crop.

    The video area is only an estimate - during a still scene it can sit well inside the real
    player - so a caption crossing the crop's edge comes out of the crop cut short ("你好" read
    as "子"). Such a box is widened to the end of the same line as the page pass saw it."""
    x0, y0, x1, y1 = crop
    e = EDGE_PX
    kept = []
    for b in outer:
        bx0, by0, bx1, by1 = b.rect
        overlaps = bx1 > x0 and bx0 < x1 and by1 > y0 and by0 < y1
        reaches_out = bx0 < x0 - e or by0 < y0 - e or bx1 > x1 + e or by1 > y1 + e
        joined = False
        if overlaps and reaches_out:
            for c in inner:
                cx0, cy0, cx1, cy1 = c.rect
                left, right = x0 > 0 and cx0 <= x0 + e and bx0 < cx0, x1 < w and cx1 >= x1 - e and bx1 > cx1
                top, bottom = y0 > 0 and cy0 <= y0 + e and by0 < cy0, y1 < h and cy1 >= y1 - e and by1 > cy1
                if not (left or right or top or bottom):
                    continue
                if left or right:  # the same line: rows overlap well, similar height
                    ov = min(cy1, by1) - max(cy0, by0)
                    if ov < 0.5 * min(cy1 - cy0, by1 - by0) or max(cy1 - cy0, by1 - by0) > 1.8 * min(cy1 - cy0, by1 - by0):
                        continue
                    if not (bx0 <= cx1 and bx1 >= cx0):
                        continue
                else:  # cut at the top / bottom: the same column of text
                    ov = min(cx1, bx1) - max(cx0, bx0)
                    if ov < 0.5 * min(cx1 - cx0, bx1 - bx0) or not (by0 <= cy1 and by1 >= cy0):
                        continue
                nx0, ny0 = (bx0 if left else cx0), (by0 if top else cy0)
                nx1, ny1 = (bx1 if right else cx1), (by1 if bottom else cy1)
                c.poly = np.array([[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]], dtype=np.float32)
                joined = True
        if not joined and not (x0 <= b.cx <= x1 and y0 <= b.cy <= y1):
            kept.append(b)
    return kept


class SubtitleEngine:
    def __init__(self, cfg: Config, ocr: OcrEngine) -> None:
        self.cfg = cfg
        self.ocr = ocr
        h = cfg.heuristics
        self.tracker = Tracker(static_seconds=h.static_seconds, danmaku_min_px_per_s=h.danmaku_min_px_per_s,
                               ttl_s=h.track_ttl_s, slot_window_s=h.slot_window_s,
                               same_threshold=cfg.subtitle.similarity_threshold)
        self.scorer = Scorer(h)
        c = cfg.capture
        self.diff = FrameDiff(pixel_threshold=c.diff_pixel_threshold, mean_threshold=c.diff_mean_threshold,
                              frac_threshold=c.diff_frac_threshold)
        self.last_picks: list[SubtitlePick] = []
        self.last_ocr_t = -1e9
        self._last_result: FrameResult | None = None
        self._confirm_next = False
        # screen layouts we switched away from: (text box rects, video area), newest last
        self._layouts: deque = deque(maxlen=4)
        # no-danmaku speed-up: when we started watching this layout, and when moving text was last seen
        self._watch_since: float | None = None
        self._danmaku_t: float | None = None
        # full-size grey copies of where a new line is likely, from the last OCR pass: (rect, pixels)
        self._bands: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        # what detection found last: in the whole frame (frame, video area, boxes), and on the page
        # around the video (frame, crop around the video, boxes)
        self._searched: tuple | None = None
        self._page: tuple | None = None

    def reset(self) -> None:
        self.tracker.reset()
        self.diff.reset()
        self.scorer.forget_corners()
        self._watch_since, self._danmaku_t = None, None
        self.last_picks = []
        self.last_ocr_t = -1e9
        self._last_result = None
        self._bands = []
        self._searched = self._page = None

    # Still scenes: the small copy that tells whether the screen changed is 320 px wide, where a
    # short line of small captions (你好 -> 再见, 是吗 -> 是的) changes fewer pixels than it takes.
    # Where captions appear is also compared at full size.
    BAND_PIXEL_DIFF = 30  # grey levels
    BAND_MIN_PIXELS = 40
    BAND_MIN_FRAC = 0.0002

    def _band_rects(self, w: int, h: int, ref, picks: list[SubtitlePick]) -> list[tuple[int, int, int, int]]:
        """The bottom 40% of the video (or screen), and a strip across the video through each
        caption on screen now (a top caption, or vertical captions, which run down the side)."""
        x0, y0, x1, y1 = (int(round(v)) for v in ref)
        rects = [(x0, y0 + int(0.6 * (y1 - y0)), x1, y1)]
        for p in picks:
            px0, py0, px1, py1 = (int(v) for v in p.rect)
            if px1 - px0 >= py1 - py0:
                m = py1 - py0
                rects.append((min(x0, px0), py0 - m, max(x1, px1), py1 + m))
            else:
                m = px1 - px0
                rects.append((px0 - m, min(y0, py0), px1 + m, max(y1, py1)))
        out = []
        for a, b, c, d in rects:
            a, b, c, d = max(0, a), max(0, b), min(w, c), min(h, d)
            if c - a >= 8 and d - b >= 8:
                out.append((a, b, c, d))
        return out

    @staticmethod
    def _grey(frame: np.ndarray, r: tuple[int, int, int, int]) -> np.ndarray:
        crop = frame[r[1]:r[3], r[0]:r[2]]
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()

    def _mark_bands(self, frame: np.ndarray, rects: list[tuple[int, int, int, int]]) -> None:
        self._bands = [(r, self._grey(frame, r)) for r in rects]

    def _bands_changed(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        for r, ref in self._bands:
            if r[2] > w or r[3] > h:
                return True
            n = int((cv2.absdiff(self._grey(frame, r), ref) > self.BAND_PIXEL_DIFF).sum())
            if n >= max(self.BAND_MIN_PIXELS, self.BAND_MIN_FRAC * ref.size):
                return True
        return False

    def _ref_rect(self, w: int, h: int, video: tuple[int, int, int, int] | None, locked: bool):
        if locked or self.cfg.heuristics.position_reference != "auto" or video is None:
            return (0.0, 0.0, float(w), float(h))
        return tuple(float(v) for v in video)

    def process(self, frame: np.ndarray, t: float | None = None, debug: bool = False,
                locked: bool = False, force: bool = False) -> FrameResult:
        t = time.monotonic() if t is None else t
        t_start = time.perf_counter()
        h, w = frame.shape[:2]
        small = self.diff.small(frame)
        self.diff.update_motion(small, t)
        video = self.diff.video_rect()

        changed = self.diff.changed_since_ocr(small) or self._bands_changed(frame)
        due =(t - self.last_ocr_t) >= self.cfg.capture.force_ocr_every_s
        # a line seen once is waiting for its confirming second sighting: don't make it wait
        # for the screen to change (still scenes) - look again right away
        due = due or self._confirm_next
        if not (force or changed or due) and self._last_result is not None:
            prev = self._last_result
            return FrameResult(t=t, frame_w=w, frame_h=h, ocr_ran=False, boxes=prev.boxes, pick=prev.pick,
                               picks=prev.picks, video_rect=video, ref_rect=prev.ref_rect)
        self.diff.mark_ocr(small)
        self.last_ocr_t = t

        ref = self._ref_rect(w, h, video, locked)
        video_known = not locked and video is not None and self.cfg.heuristics.position_reference == "auto"
        ocfg = self.cfg.ocr
        timings: dict[str, float] = {}
        if ocfg.mode == "full" or not self.ocr.two_stage_available:
            boxes = self.ocr.full(frame)
            timings.update(self.ocr.last_timings)
            self._check_layout(boxes)
            self.tracker.associate(boxes, frame, t, right_edge=self._danmaku_edge(ref))
        else:
            cropped = video_known and ocfg.video_detect
            boxes = self._detect(frame, video if video_known else None)
            timings.update(self.ocr.last_timings)
            if self._check_layout(boxes):
                video = self.diff.video_rect()  # put back if this is a page we were on before
                video_known = not locked and video is not None and self.cfg.heuristics.position_reference == "auto"
                ref = self._ref_rect(w, h, video, locked)
                if cropped:
                    # that search was around the last page's video: a caption on this page can
                    # have been cut in two by it, so search again
                    t_det = timings.get("det", 0.0)
                    boxes = self._detect(frame, video if video_known else None)
                    timings["det"] = t_det + self.ocr.last_timings.get("det", 0.0)
            self.tracker.associate(boxes, frame, t, right_edge=self._danmaku_edge(ref))
            frame_ref = (0.0, 0.0, float(w), float(h))
            self.scorer.prescore(boxes, ref, self.last_picks[:1], locked, alt_ref=None if ref == frame_ref else frame_ref)
            ranked = sorted(boxes, key=lambda b: b.score, reverse=True)
            limit = ocfg.debug_max_rec if debug else ocfg.max_rec_candidates
            unread = [b for b in ranked if b.text is None]
            if video_known:
                # Subtitles can only be inside the video: read every unread box there first, so
                # page text around the player can't crowd out a caption placed off-centre.
                vx0, vy0, vx1, vy1 = ref
                inside = [b for b in unread if vx0 <= b.cx <= vx1 and vy0 <= b.cy <= vy1]
                # Tallest first: captions are drawn bigger than danmaku, and with heavy danmaku
                # there can be more boxes inside the video than reads per tick.
                inside.sort(key=lambda b: b.h, reverse=True)
                ids = {id(b) for b in inside}
                unread = inside + [b for b in unread if id(b) not in ids]
            # The best few by position come first whatever their size: with 8 danmaku a little taller
            # than the caption on screen, the caption was never read.
            best = [b for b in ranked[: max(0, ocfg.always_recognize_top)] if b.text is None]
            ids = {id(b) for b in best}
            pending = (best + [b for b in unread if id(b) not in ids])[: max(limit, len(best))]
            self.ocr.recognize(frame, pending)
            timings.update({k: v for k, v in self.ocr.last_timings.items() if k != "det"})
            timings["reused"] = sum(1 for b in boxes if "reused" in b.flags)
        self.tracker.update(boxes, t)
        # Only the main caption gives the "where it was last time" bonus: a wrong second caption
        # mustn't help nearby text through on the next tick.
        quick = self._quick(t)
        picks = self.scorer.score_all(boxes, ref, self.last_picks[:1], locked, video_known=video_known, quick=quick)
        self._note_danmaku(t)
        pick = picks[0] if picks else None
        # last_picks feed the hysteresis bonus; keep them briefly across a blank frame
        if picks:
            self.last_picks, self._last_pick_t = picks, t
        elif not self._recent_pick(t):
            self.last_picks = []
        self._mark_bands(frame, self._band_rects(w, h, ref, picks))
        timings["total"] = time.perf_counter() - t_start
        res = FrameResult(t=t, frame_w=w, frame_h=h, ocr_ran=True, boxes=boxes, pick=pick, picks=picks, video_rect=video,
                          ref_rect=ref, timings=timings, pending_text=self.scorer.pending_text, quick=quick)
        # (a box near the last caption isn't flagged "new", but off-centre it is looked at twice as well)
        self._confirm_next = bool(self.scorer.pending_text) or any(
            ("new" in b.flags or b.features.get("hits", 2) < 2) and "offcenter" not in b.flags
            and ("new" in b.flags or "subtitle" not in b.flags) and b.score >= self.cfg.heuristics.min_score - 3
            for b in boxes)
        self._last_result = res
        return res

    def _detect(self, frame: np.ndarray, video) -> list[TextBox]:
        """Text boxes in the frame. If it's pixel for pixel the one searched last (a still screen's
        regular scan, the second look at a new caption), they are the same boxes: comparing takes
        1 ms, searching 100-300. (The frames kept here are the grabber's own copies, never reused.)"""
        last = self._searched
        if last is not None and last[1] == video and _same_pixels(last[0], frame):
            self.ocr.last_timings = {"det": 0.0}
        else:
            last = self._searched = (frame, video, _copies(self._search(frame, video)))
        return _copies(last[2])

    def _search(self, frame: np.ndarray, video) -> list[TextBox]:
        """With the video area known (ocr.video_detect), the video is searched on its own, so it's
        shrunk far less than the whole screen would be (on a 2256x1504 screen: 91% instead of 57% of
        its size), and the page around it on a small copy."""
        o = self.cfg.ocr
        if video is None or not o.video_detect:
            return join_columns(self.ocr.detect(frame))
        h, w = frame.shape[:2]
        vx0, vy0, vx1, vy1 = video
        m = int(0.02 * max(vx1 - vx0, vy1 - vy0))
        x0, y0, x1, y1 = max(0, vx0 - m), max(0, vy0 - m), min(w, vx1 + m), min(h, vy1 + m)
        if (x1 - x0 >= 0.98 * w) if w >= h else (y1 - y0 >= 0.98 * h):
            # The video spans the screen's long side (fullscreen, or a full-width player), so the
            # crop would be searched at the same scale as the whole screen: search the whole
            # screen at once. The strips left over (letterbox bars, the page above) then come at
            # full size, and the pass over the small copy (~70 ms of a 570 ms scan) is saved.
            return join_columns(self.ocr.detect(frame))
        crop = (x0, y0, x1, y1)
        inner = self.ocr.detect(np.ascontiguousarray(frame[y0:y1, x0:x1]))
        t_det = self.ocr.last_timings.get("det", 0.0)
        for b in inner:
            b.poly = b.poly + np.array([x0, y0], dtype=np.float32)
        outer = self._page_again(frame, crop, inner)
        if outer is None:
            f = min(1.0, float(o.page_detect_side) / max(h, w))
            page = cv2.resize(frame, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else frame
            outer = self.ocr.detect(page)
            t_det += self.ocr.last_timings.get("det", 0.0)
            for b in outer:
                b.poly = b.poly / np.float32(f)
            self._page = (frame, crop, _copies(outer))
        kept = _join_cut_lines(inner, outer, crop, w, h)
        self.ocr.last_timings = {"det": t_det}
        return join_columns(inner + kept)

    def _page_again(self, frame: np.ndarray, crop, inner: list[TextBox]) -> list[TextBox] | None:
        """The boxes around the video from the last time the page was searched, if nothing there has
        changed since: while a video plays, the page around it mostly doesn't. None: search it."""
        if self._page is None or self._page[1] != crop or self._page[0].shape != frame.shape:
            return None
        old, _, outer = self._page
        x0, y0, x1, y1 = crop
        h, w = frame.shape[:2]
        e = EDGE_PX
        for b in inner:  # a line cut off by the crop's edge: the page pass has to say how far it goes
            bx0, by0, bx1, by1 = b.rect
            if (x0 > 0 and bx0 <= x0 + e) or (y0 > 0 and by0 <= y0 + e) or (x1 < w and bx1 >= x1 - e) or (y1 < h and by1 >= y1 - e):
                return None
        for b in outer:  # ...as it did last time, and that line has gone
            bx0, by0, bx1, by1 = b.rect
            if (bx1 > x0 and bx0 < x1 and by1 > y0 and by0 < y1
                    and (bx0 < x0 - e or by0 < y0 - e or bx1 > x1 + e or by1 > y1 + e)):
                return None
        around = (np.s_[:y0], np.s_[y1:], np.s_[y0:y1, :x0], np.s_[y0:y1, x1:])
        return _copies(outer) if all(_same_pixels(old[s], frame[s]) for s in around) else None

    LAYOUT_MIN_STILL = 3  # text that stood still last scan, needed to tell a layout change from danmaku

    def _check_layout(self, boxes: list[TextBox]) -> bool:
        """A different window came to the front (or the page scrolled): almost none of the text
        boxes are where they were. Forget positions, 'changing' spots and the video area, since
        they describe the old layout. Text memory is kept."""
        from .tracker import iou_matrix

        tracks = [tr for tr in self.tracker.tracks.values() if tr.missed == 0]
        if len(tracks) < 10 or len(boxes) < 10:
            return False
        rects = [b.rect for b in boxes]
        matched = int((iou_matrix(rects, [tr.rect for tr in tracks]).max(axis=1) >= 0.5).sum())
        if matched / len(boxes) >= 0.25:
            return False
        # A page we were on before (switching back to the video page from another window) brings
        # its video area back at once.
        back = next((video for old_rects, video in reversed(self._layouts) if _same_layout(rects, old_rects)), None)
        # Fast danmaku also leaves few boxes where they were: a comment that moves more than about
        # a third of its length between scans never lines up with itself. In a fullscreen video
        # with little other text that happened on every scan, and the reset each time kept every
        # subtitle from being confirmed. A real change also takes away the text that stood still.
        still = [tr for tr in tracks if tr.hits >= 2 and not tr.moving]
        if len(still) >= self.LAYOUT_MIN_STILL:
            if float((iou_matrix([tr.rect for tr in still], rects).max(axis=1) >= 0.5).mean()) >= 0.25:
                return False
        elif back is None:
            return False  # too little text stood still to tell a new layout from danmaku
        log.info("screen layout changed (%d of %d text boxes moved); resetting position tracking",
                 len(boxes) - matched, len(boxes))
        # Remember the layout we're leaving, for coming back to it.
        leaving = self.diff.video_rect()
        if leaving is not None:
            self._layouts.append(([tr.rect for tr in tracks], leaving))
        self.tracker.reset()
        self.diff.reset_motion()
        if back is not None:
            self.diff.restore(back)
            log.info("back on a page seen before; video area restored")
        else:
            self._watch_since = None  # a page we don't know: wait for it to prove danmaku-free
        self.scorer.forget_corners()  # another page's corners (re-learnt within a few scans)
        self.last_picks = []
        self._last_pick_t = -1e9
        return True

    DANMAKU_MIN_SLIDES = 3
    DANMAKU_WINDOW_S = 15.0

    def _note_danmaku(self, t: float) -> None:
        """Danmaku = text keeps sliding: several slides within a short time. A one-off (a
        watermark's box changing shape) doesn't count, nor does text only remembered as danmaku."""
        if sum(1 for s in self.tracker.slides if t - s <= self.DANMAKU_WINDOW_S) >= self.DANMAKU_MIN_SLIDES:
            self._danmaku_t = t

    def _danmaku_edge(self, ref: tuple[float, float, float, float]) -> float:
        """Where danmaku comes in: the right edge of the video. Nowhere if the user says there is none."""
        return float("inf") if self.cfg.heuristics.danmaku == "off" else ref[2]

    def _quick(self, t: float) -> bool:
        """Can the second-sighting wait (which guards against danmaku that hasn't moved yet) be
        skipped? heuristics.danmaku: "off" = yes, "on" = no, "auto" = when no danmaku was seen for
        no_danmaku_after_s, counting from when we started watching this screen layout."""
        h = self.cfg.heuristics
        if self._watch_since is None:
            self._watch_since = t
        mode = str(h.danmaku).lower()
        if not h.confirm_new_boxes or mode == "on":
            return False
        if mode == "off":
            return True
        quiet_from = max(self._watch_since, self._danmaku_t if self._danmaku_t is not None else -1e9)
        return t - quiet_from >= h.no_danmaku_after_s

    def _recent_pick(self, t: float) -> bool:
        # keep the previous pick around briefly for hysteresis across a blank frame
        return t - getattr(self, "_last_pick_t", -1e9) < 2.0


class SubtitleState:
    """Turns per-frame picks into 'show this new subtitle' / 'clear' events."""

    def __init__(self, cfg: SubtitleCfg) -> None:
        self.cfg = cfg
        self.current: str | None = None
        self.current_rect: tuple[int, int, int, int] | None = None
        self.last_seen = -1e9
        self.shown_t = -1e9  # when the current line was shown
        self.conf: float | None = None  # OCR confidence (lowest character) of the reading shown
        self.new_line = False  # the last text update() returned was a new line, not a better reading
        self._cand: str | None = None
        self._cand_n = 0
        self.cand_rect: tuple[int, int, int, int] | None = None

    @property
    def pending(self) -> str | None:
        """A new reading waiting for more stability_frames before it's shown."""
        return self._cand

    def _misread(self, text: str, t: float, rect) -> str | None:
        """The same line read differently (danmaku crossing it, or an animated caption), not a
        new line: same spot, moments later, sharing most characters. Returns "whole" (about as
        long as the current line), "part" (much shorter, inside it) or None."""
        c = self.cfg
        if not c.same_spot_min_shared or rect is None or self.current_rect is None or t - self.last_seen > 1.5:
            return None
        a, b = normalize(text), normalize(self.current)
        if not a or not b:
            return None
        shared = shared_share(a, b)
        ratio = min(len(a), len(b)) / max(len(a), len(b))
        if len(a) > len(b) and ratio < 0.6:
            return None  # much longer = more of the line was revealed (typewriter / fade-in): news
        if ratio >= 0.6 and iou(rect, self.current_rect) >= 0.5 and shared >= c.same_spot_min_shared:
            return "whole"
        # Shorter: part of the line, read through danmaku (too garbled for the fragment rule). It
        # sits inside the line's area, so measure overlap against its own size, and ask for more
        # shared characters than for a whole-line reading.
        if len(a) < len(b):
            ix = max(0, min(rect[2], self.current_rect[2]) - max(rect[0], self.current_rect[0]))
            iy = max(0, min(rect[3], self.current_rect[3]) - max(rect[1], self.current_rect[1]))
            area = max(1, (rect[2] - rect[0]) * (rect[3] - rect[1]))
            if len(a) >= 2 and ix * iy / area >= 0.5 and shared >= max(0.65, c.same_spot_min_shared):
                return "part"
        return None

    REVEAL_S = 2.0  # how long after a line is shown a fuller reading of it replaces it
    UPGRADE_S = 2.0  # how long after a line is shown a surer reading of it replaces it
    UPGRADE_MARGIN = 0.1  # ...by at least this much (lowest character confidence)

    def _surer(self, text: str, t: float, conf: float | None) -> bool:
        """The same line read again with as many characters but more confidently: the first
        reading caught the caption still animating in (溥士人呢 0.58 -> 博士人呢 0.99)."""
        if conf is None or self.conf is None or t - self.shown_t > self.UPGRADE_S:
            return False
        a, b = normalize(text), normalize(self.current)
        return a != b and len(a) == len(b) and conf >= self.conf + self.UPGRADE_MARGIN

    def _revealed_more(self, text: str, t: float, rect) -> bool:
        """Moments after the line was shown, a reading with all of it plus a few more characters:
        it was caught still appearing (fading in, typed out, a line still missing). Show the
        fuller reading instead of treating it as the same line."""
        if t - self.shown_t > self.REVEAL_S:
            return False
        a, b = normalize(text), normalize(self.current)
        if len(a) < len(b) + 3 or not b:
            return False
        if rect is not None and self.current_rect is not None and _overlap(rect, self.current_rect) < 0.5:
            return False
        return shared_share(a, b) >= 0.9

    SURE = 0.9  # confidence of a reading's least sure character

    def _another_line(self, text: str, conf: float | None) -> bool:
        """Other Chinese characters in the line's place, and every one of them as sure as those of the
        line: 是吗 -> 是的, 我知道了 -> 我不知道. A misreading has a character that the OCR was unsure of, a
        piece of the line has no characters of its own, and the line with danmaku against it has all of
        the line's. (``conf`` is that of the Chinese characters: other letters may be misread.)"""
        if conf is None or self.conf is None or min(conf, self.conf) < self.SURE:
            return False
        a, b = normalize(text), normalize(self.current)
        return (len(a) >= 0.6 * len(b) and _chinese(a) != _chinese(b)
                and not is_same(a, b, self.cfg.similarity_threshold)
                and not is_fragment(a, b, 1.0)
                and not (len(a) > len(b) and shared_share(a, b) >= 0.85))

    def classify(self, text: str, t: float, rect=None) -> str | None:
        """Is ``text`` the current line again? "whole" (same line, or a misread of it), "part"
        (a piece of it) or None (something else)."""
        if not self.current:
            return None
        if self._revealed_more(text, t, rect):
            return None
        if is_same(text, self.current, self.cfg.similarity_threshold):
            return "whole"
        if is_fragment(text, self.current) and (rect is None or self.current_rect is None
                                                or _overlap(rect, self.current_rect) >= 0.5):
            return "part"
        return self._misread(text, t, rect)

    def update(self, text: str | None, t: float, rect: tuple[int, int, int, int] | None = None,
               conf: float | None = None, looked: bool = True) -> str | None:
        """Returns new subtitle text, "" to clear, or None for no change. ``rect`` is where the
        reading is on screen, ``conf`` the OCR's lowest character confidence for it (both optional).
        ``looked`` False: the screen hasn't changed, and this is the last reading once more."""
        c = self.cfg
        if text:
            kind = self.classify(text, t, rect)
            need = max(1, c.stability_frames)
            if kind and self._another_line(text, conf):
                # Probably a new line. Danmaku crossing the line can be read surely too, but it goes on:
                # look twice, and leave the line up until then.
                self.last_seen = t
                if not looked:
                    return None
                kind, need = None, max(2, need)
            if kind:
                # same line again, part of it (e.g. half hidden behind the player's controls),
                # or a misread of it
                self.last_seen = t
                if rect is not None and kind == "whole":  # a part sits inside the line; keep the line's place
                    self.current_rect = rect
                self._cand, self._cand_n = None, 0
                if self._surer(text, t, conf):
                    self.current, self.conf = text, conf  # shown_t stays: one window per line
                    self.new_line = False
                    return self.current
                if conf is not None and self.conf is not None and normalize(text) == normalize(self.current):
                    self.conf = max(self.conf, conf)
                return None
            if self._cand and is_same(text, self._cand, c.similarity_threshold):
                self._cand_n += 1
                self._cand = text  # keep the latest reading
            else:
                self._cand, self._cand_n = text, 1
            self.cand_rect = rect
            if self._cand_n >= need:
                self.new_line = not (self.current and self._revealed_more(self._cand, t, rect))
                self.current, self.last_seen, self.current_rect = self._cand, t, rect
                self.shown_t = t
                self.conf = conf
                self._cand, self._cand_n = None, 0
                return self.current
            return None
        self._cand, self._cand_n = None, 0
        if self.current and t - self.last_seen > c.clear_after_s:
            self.current = None
            return ""
        return None

    def clear_now(self) -> bool:
        """Drop the current line at once. True if there was one."""
        had = bool(self.current)
        self.current, self._cand, self._cand_n = None, None, 0
        return had


def _chinese(text: str) -> str:
    return "".join(ch for ch in text if has_cjk(ch))


def _overlap(a, b) -> float:
    """Intersection over the smaller of two rects (0-1)."""
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / max(small, 1)


CaptionEvent = tuple  # (slot id, text ("" = clear), rect or None)


class CaptionSlots:
    """Several captions at once (e.g. one at the top and one at the bottom of the video, or
    speech bubbles). Each caption on screen gets a slot with its own SubtitleState, so its lines
    are deduplicated and cleared on their own. Picks are matched to slots by text first (the
    same line again, a piece of it, a misread), then by position (a new line where another one
    was)."""

    def __init__(self, cfg: SubtitleCfg) -> None:
        self.cfg = cfg
        self.slots: dict[int, SubtitleState] = {}
        self._next_id = 0

    def pending(self) -> list[str]:
        return [st.pending for st in self.slots.values() if st.pending]

    def clear_all(self) -> list[int]:
        """Forget every caption (paused, or the source went away). Returns the slots that were
        showing one, so they can be taken down."""
        shown = [sid for sid, st in self.slots.items() if st.current]
        self.slots.clear()
        return shown

    def update(self, picks: list, t: float, looked: bool = True) -> list:
        """``picks``: (text, rect[, OCR confidence]) of each caption seen this tick, best first. ``looked``
        False: nothing was read this tick, they are the last ones again. Returns events (slot id, new
        text or "" to clear, rect)."""
        free = dict(self.slots)
        pairs: list[tuple[int, int]] = []  # (pick index, slot id)
        rest = list(range(len(picks)))
        for by_text in (True, False):
            for i in list(rest):
                text, rect = picks[i][:2]
                best, best_v = None, 0.0
                for sid, st in free.items():
                    if by_text:
                        v = {"whole": 1.0, "part": 0.5}.get(st.classify(text, t, rect), 0.0)
                    else:  # a new line where this slot's line (or its candidate) is
                        v = max(_overlap(rect, st.current_rect if st.current else None), _overlap(rect, st.cand_rect))
                        v = v if v >= 0.5 else 0.0
                    if v > best_v:
                        best, best_v = sid, v
                if best is not None:
                    pairs.append((i, best))
                    del free[best]
                    rest.remove(i)
        for i in list(rest):
            # a piece of a caption another pick already stands for (a box the merge missed)
            text, rect = picks[i][:2]
            if any(self.slots[sid].classify(text, t, rect) for _, sid in pairs):
                rest.remove(i)
        for i in rest:
            sid, self._next_id = self._next_id, self._next_id + 1
            self.slots[sid] = SubtitleState(self.cfg)
            pairs.append((i, sid))
        events = []
        for i, sid in sorted(pairs):
            text, rect = picks[i][:2]
            ev = self.slots[sid].update(text, t, rect, picks[i][2] if len(picks[i]) > 2 else None, looked)
            if ev:
                events.append((sid, ev, rect))
        new_line = any(self.slots[sid].new_line for sid, _, _ in events)
        for sid in list(free):
            st = self.slots[sid]
            # A new line appeared and this caption wasn't seen: it ended (captions changing
            # places, e.g. a top caption followed by a bottom one). Otherwise wait clear_after_s.
            if new_line and st.current:
                st.clear_now()
                events.append((sid, "", None))
            elif st.update(None, t) == "":
                events.append((sid, "", None))
        for sid in list(self.slots):
            st = self.slots[sid]
            if not st.current and not st.pending:
                del self.slots[sid]
        return events


def compute_lock_rect(samples: list[tuple[int, int, int, int]], line_heights: list[float], cfg: LockCfg,
                      video_rect: tuple[int, int, int, int] | None = None,
                      bounds: tuple[int, int, int, int] | None = None) -> tuple[int, int, int, int] | None:
    """Region to scan from now on, from recent subtitle boxes (x0, y0, x1, y1, screen px).

    Returns (left, top, width, height) or None if there aren't enough samples.
    """
    if len(samples) < cfg.min_samples:
        return None
    a = np.array(samples, dtype=np.float64)
    lh = float(np.median(line_heights)) if line_heights else float(np.median(a[:, 3] - a[:, 1]))
    pad = cfg.pad_lines * lh
    y0 = np.percentile(a[:, 1], 5) - pad
    y1 = np.percentile(a[:, 3], 95) + pad
    if video_rect is not None:
        x0, x1 = float(video_rect[0]), float(video_rect[2])
    else:
        cx = float(np.median((a[:, 0] + a[:, 2]) / 2))
        half = float(np.max(a[:, 2] - a[:, 0])) / 2 * cfg.widen_x + lh
        x0, x1 = cx - half, cx + half
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        x0, y0, x1, y1 = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
    if x1 - x0 < 20 or y1 - y0 < 10:
        return None
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


class LockSampler:
    """Remembers where subtitles have been appearing (screen coordinates)."""

    def __init__(self, cfg: LockCfg) -> None:
        self.cfg = cfg
        self.rects: deque = deque(maxlen=cfg.max_samples)
        self.heights: deque = deque(maxlen=cfg.max_samples)

    def add(self, rect: tuple[int, int, int, int], line_height: float) -> None:
        self.rects.append(rect)
        self.heights.append(line_height)

    def clear(self) -> None:
        self.rects.clear()
        self.heights.clear()

    def compute(self, video_rect=None, bounds=None):
        return compute_lock_rect(list(self.rects), list(self.heights), self.cfg, video_rect, bounds)
