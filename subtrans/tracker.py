"""Cross-frame tracking of text boxes.

What it tells the scorer about each box:
  * ``static``   - same content at the same place for longer than ``static_seconds``
                   (logos, watermarks, channel names, page UI)
  * ``moving``   - the same text is drifting horizontally (danmaku / bullet comments)
  * ``changing`` - many different texts have appeared at this spot recently
                   (what subtitles do; tracked per "slot" because a new subtitle
                   line usually has a different width than the previous one)
It also lets the pipeline reuse earlier recognitions for boxes whose pixels have
not changed, so steady page text is only recognised once.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from rapidfuzz.distance import LCSseq

from .dedupe import is_same, normalize, shared_share
from .ocr import TextBox, crop_look, same_look


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)


def iou_matrix(a, b) -> np.ndarray:
    """IoU of every rect in ``a`` with every rect in ``b`` (lists of (x0, y0, x1, y1)): shape (len(a), len(b))."""
    A = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    B = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(inter > 0, inter / np.maximum(union, 1e-9), 0.0)


def memory_coverage(n: str, mem: dict[str, float]) -> float:
    """Best share of ``n``'s characters (in order) found in any single remembered text.

    Uses the longest common subsequence, so "1234人正在看 条弹幕" (half-read) and
    "倍速 1234人正在看..." (two boxes merged) both match "1234人正在看，已装填5678条弹幕".
    Remembered texts much longer than ``n`` are skipped: a short line would match a long
    paragraph's scattered characters by chance. Texts of 1-2 characters can only match
    themselves, so a nav item like "直播" never suppresses a subtitle that contains it.
    """
    L = len(n)
    if L == 0 or not mem:
        return 0.0
    if n in mem:
        return 1.0
    best = 0.0
    for s in mem:
        ls = len(s)
        if ls > max(3 * L, L + 12) or (ls < 3 and ls < L):
            continue
        v = LCSseq.similarity(n, s) / L
        if v > best:
            best = v
            if best >= 0.999:
                break
    return best


@dataclass
class Track:
    id: int
    rect: tuple[float, float, float, float]
    first_seen: float
    last_seen: float
    content_since: float  # when the current content (text / pixels) started
    text: str | None = None
    rec_score: float = 0.0
    poly: np.ndarray | None = None  # the box as detected this scan
    look: np.ndarray | None = None  # small copy of the pixels .text was read from
    look_poly: np.ndarray | None = None  # ...and the box they were in
    trim: tuple[float, float] | None = None  # TextBox.trim at that time (danmaku cut off a caption)
    glyph: float | None = None
    raw_text: str | None = None
    min_conf: float | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=12))  # (t, cx, cy, w, trimmed, cut, text)
    vx: float = 0.0
    moving: bool = False
    moving_hits: int = 0
    came_in: bool = False  # .moving was concluded from _comes_in: undone if it comes to rest
    hits: int = 1  # how many ticks this box was seen at (about) the same place (not those right after another)
    hit_t: float = -1e9  # when the last of them was
    hit_x0: float = 0.0  # and where the box began then
    missed: int = 0  # consecutive OCR passes this track was not seen

    @property
    def h(self) -> float:
        return self.rect[3] - self.rect[1]

    @property
    def cy(self) -> float:
        return (self.rect[1] + self.rect[3]) / 2

    @property
    def cx(self) -> float:
        return (self.rect[0] + self.rect[2]) / 2


@dataclass
class Slot:
    """A spot (centre-x, centre-y, line height) where text keeps appearing."""

    cx: float
    cy: float
    h: float
    last_seen: float
    texts: deque = field(default_factory=lambda: deque(maxlen=20))  # (t, normalized text)

    def add_text(self, t: float, text: str, threshold: float) -> None:
        if not text:
            return
        if self.texts and is_same(self.texts[-1][1], text, threshold):
            return
        self.texts.append((t, normalize(text)))

    def distinct_recent(self, now: float, window: float, threshold: float = 85.0) -> int:
        """How many different texts were seen here lately. One text read two ways in turn is two."""
        seen: list[str] = []
        for t, text in self.texts:
            if now - t <= window and not any(is_same(text, s, threshold) for s in seen):
                seen.append(text)
        return len(seen)


class Tracker:
    def __init__(self, static_seconds: float = 8.0, danmaku_min_px_per_s: float = 40.0,
                 ttl_s: float = 2.0, slot_window_s: float = 30.0, same_threshold: float = 85.0) -> None:
        self.static_seconds = static_seconds
        self.danmaku_min_px_per_s = danmaku_min_px_per_s
        self.ttl_s = ttl_s
        self.slot_window_s = slot_window_s
        self.same_threshold = same_threshold
        self.tracks: dict[int, Track] = {}
        self.slots: list[Slot] = []
        self.static_mem: dict[str, float] = {}  # normalized text -> last time seen static
        self.moving_mem: dict[str, float] = {}  # normalized text -> last time seen moving
        self.slides: deque = deque(maxlen=64)  # times a box was newly seen sliding left (danmaku evidence)
        self._ids = itertools.count(1)
        self._frame: np.ndarray | None = None  # between associate() and update()
        self._near_edge = 0.0

    def reset(self) -> None:
        """Forget positions (capture area changed). Text memory is kept: it isn't positional."""
        self.tracks.clear()
        self.slots.clear()

    def clear_memory(self) -> None:
        self.static_mem.clear()
        self.moving_mem.clear()

    # ------------------------------------------------------------ stage 1
    def associate(self, boxes: list[TextBox], frame: np.ndarray, t: float, right_edge: float | None = None) -> None:
        """Match boxes to tracks by position; reuse text where pixels are unchanged.

        Called before recognition. Sets ``box.track_id`` and, when possible,
        ``box.text`` (flag ``reused``). ``right_edge``: where the video ends, which cuts off
        danmaku that is still coming in.
        """
        self._frame = frame
        edge = right_edge if right_edge is not None else frame.shape[1]
        self._near_edge = edge - 0.2 * frame.shape[1]  # danmaku gets no further in one or two scans
        edge_margin = self.EDGE_FRAC * frame.shape[1]  # the video area is an estimate
        used: set[int] = set()
        existing = list(self.tracks.values())
        m = iou_matrix([b.rect for b in boxes], [tr.rect for tr in existing]) if existing and boxes else None
        taken = np.zeros(len(existing), dtype=bool)
        for k, b in enumerate(boxes):
            best = None
            if m is not None:
                row = np.where(taken, 0.0, m[k])
                j = int(np.argmax(row))
                if row[j] > 0.5:
                    best = existing[j]
                    taken[j] = True
            cut = b.x0 < edge and b.x1 >= edge - max(edge_margin, 0.5 * min(b.w, b.h))
            if best is None:
                tr = Track(id=next(self._ids), rect=b.rect, first_seen=t, last_seen=t, content_since=t, hit_t=t,
                           hit_x0=b.x0)
                self.tracks[tr.id] = tr
            else:
                # NB: content_since is driven by recognised *text* (see update()); its pixels
                # change constantly for text drawn over moving video, e.g. watermarks.
                tr = best
                tr.rect = b.rect
                tr.last_seen = t
                if t - tr.hit_t >= self.MOVED_AFTER_S:
                    # Coming in at the edge, with more of it in view each time, it isn't at the same place.
                    # (_comes_in needs two characters to know the line by, and has seen only one so far.)
                    if not (cut and b.x0 < tr.hit_x0 - 0.25 * b.h):
                        tr.hits += 1
                    tr.hit_t, tr.hit_x0 = t, b.x0
                tr.missed = 0
                if tr.text is not None and b.text is None and self._unchanged(tr, b, frame):
                    b.text = tr.text
                    b.rec_score = tr.rec_score
                    b.flags.add("reused")
                    b.raw_text = tr.raw_text
                    b.min_conf = tr.min_conf
                    if tr.trim:  # same pixels, so the same part of the box is the caption
                        b.apply_trim(*tr.trim)
                        if tr.glyph:
                            b.features["glyph"] = tr.glyph
            tr.poly = b.poly
            if cut:
                b.features["cut"] = 1.0
            used.add(tr.id)
            b.track_id = tr.id
            b.features["age"] = t - tr.content_since
            b.features["hits"] = float(tr.hits)
        self._expire(t, used)
        self._expire_memory(t)

    EDGE_FRAC = 0.012  # of the frame's width

    WOBBLE = 0.25  # of a character: how far each edge of a box may be off for it to be the same box

    def _unchanged(self, tr: Track, b: TextBox, frame: np.ndarray) -> bool:
        """The pixels are the ones the track's text was read from.

        The detector finds the same text a few pixels off from scan to scan, so it isn't the new
        box's pixels that are compared but the ones that were read. The edges have to agree closely:
        with a character added at the end, those pixels are the same too."""
        if tr.look is None:
            return False
        p, q = tr.look_poly, b.poly
        tol = self.WOBBLE * min(b.w, b.h)
        if (np.abs(p.min(axis=0) - q.min(axis=0)) > tol).any() or (np.abs(p.max(axis=0) - q.max(axis=0)) > tol).any():
            return False
        return same_look(tr.look, crop_look(frame, p))

    # ------------------------------------------------------------ stage 2
    def update(self, boxes: list[TextBox], t: float) -> None:
        """After recognition: record text, detect horizontal motion, update slots."""
        for b in boxes:
            tr = self.tracks.get(b.track_id) if b.track_id is not None else None
            if tr is None:
                continue
            if b.text is not None and "reused" not in b.flags:
                if tr.text is not None and not is_same(tr.text, b.text, self.same_threshold):
                    tr.content_since = t
                    if tr.moving and shared_share(tr.text, b.text) < self.SAME_LINE_SHARE:
                        # The danmaku has moved on and something else is in its place, a caption maybe:
                        # start afresh. (More or less of the same line is still that danmaku, coming in
                        # or going out.)
                        tr.moving, tr.came_in, tr.moving_hits, tr.vx = False, False, 0, 0.0
                        tr.hits, tr.hit_t, tr.hit_x0 = 1, t, b.x0
                        tr.history.clear()
                        b.features["hits"] = 1.0
                elif tr.text is None and tr.history and tr.history[-1][5]:
                    # Seen before, cut off by the edge of the video, but not read then (too much on screen).
                    # Whether it moves shows by its text, so this counts as the first look.
                    tr.hits, tr.hit_t, tr.hit_x0 = 1, t, b.x0
                    b.features["hits"] = b.features["cut"] = 1.0
                tr.text = b.text
                tr.rec_score = b.rec_score
                if self._frame is not None:
                    tr.look, tr.look_poly = crop_look(self._frame, tr.poly), tr.poly
                tr.trim, tr.glyph, tr.raw_text = b.trim, b.features.get("glyph"), b.raw_text
                tr.min_conf = b.min_conf
            tr.history.append((t, b.cx, b.cy, b.w, b.trim is not None, "cut" in b.features, tr.text))
        self._frame = None

        self._detect_motion(boxes, t)

        for b in boxes:
            tr = self.tracks.get(b.track_id) if b.track_id is not None else None
            age = t - tr.content_since if tr else 0.0
            b.features["age"] = age
            if tr and tr.moving:
                b.flags.add("moving")
            # static = the *same recognised text* has stayed put; unread boxes can't be judged
            if tr and tr.text is not None and age >= self.static_seconds and "moving" not in b.flags:
                b.flags.add("static")
            if b.text and "moving" not in b.flags:
                slot = self._slot_for(b, t)
                slot.add_text(t, b.text, self.same_threshold)
                b.features["slot_distinct"] = float(
                    slot.distinct_recent(t, self.slot_window_s, self.same_threshold))
            self._apply_memory(b, t)

    SAME_LINE_SHARE = 0.6  # of the shorter text's characters: two readings of parts of one line

    # ------------------------------------------------------------ text memory
    # Texts that have been static (page UI, watermarks) or that scrolled by (danmaku) are
    # remembered by content, not position. When a window moves or the OCR merges two lines
    # or reads half a line, the box is new and its text differs, so per-box tracking can't
    # recognise it. If most of a new box's text matches a remembered text, flag it.
    MEM_STATIC_COVERAGE = 0.75
    MEM_MOVING_COVERAGE = 0.7
    MEM_STATIC_TTL = 180.0
    MEM_MOVING_TTL = 30.0
    MEM_MAX = 500

    def _apply_memory(self, b: TextBox, t: float) -> None:
        n = normalize(b.text) if b.text else ""
        if len(n) < 2:
            return
        if "moving" in b.flags:
            self._remember(self.moving_mem, n, t)
        elif "static" in b.flags and b.features.get("slot_distinct", 1.0) <= 1:
            self._remember(self.static_mem, n, t)
        else:
            cs = memory_coverage(n, self.static_mem)
            cm = memory_coverage(n, self.moving_mem)
            b.features["mem_static"] = round(cs, 2)
            b.features["mem_moving"] = round(cm, 2)
            if cs >= self.MEM_STATIC_COVERAGE:
                b.flags.add("known_static")
            if cm >= self.MEM_MOVING_COVERAGE:
                b.flags.add("known_moving")

    def _remember(self, mem: dict[str, float], n: str, t: float) -> None:
        mem[n] = t
        if len(mem) > self.MEM_MAX:
            for k in sorted(mem, key=mem.get)[: len(mem) - self.MEM_MAX]:
                del mem[k]

    def _expire_memory(self, t: float) -> None:
        for mem, ttl in ((self.static_mem, self.MEM_STATIC_TTL), (self.moving_mem, self.MEM_MOVING_TTL)):
            for k in [k for k, seen in mem.items() if t - seen > ttl]:
                del mem[k]

    # ------------------------------------------------------------ internals
    MAX_MISSED = 3
    # Long enough for danmaku to have moved half its height, and shorter than scans are apart: the second
    # look at a box confirms it, so whether it moves has to be known by then.
    MOVED_AFTER_S = 0.15
    SLOW_AFTER_S = 0.3  # slow danmaku moves too little in less (under half its height)

    def _expire(self, t: float, seen: set[int]) -> None:
        # Expire by missed OCR passes, not wall time: on a static screen OCR only runs every
        # force_ocr_every_s, and tracks must survive that gap to ever become 'static'.
        for tr in list(self.tracks.values()):
            if tr.id in seen:
                continue
            tr.missed += 1
            if tr.missed >= self.MAX_MISSED or t - tr.last_seen > 60:
                del self.tracks[tr.id]
        self.slots = [s for s in self.slots if t - s.last_seen <= self.slot_window_s]

    def _detect_motion(self, boxes: list[TextBox], t: float) -> None:
        """Danmaku: a recognised text whose box moved horizontally since we last saw it.

        Danmaku boxes rarely overlap themselves between OCR ticks, so IoU matching
        gives them a fresh track each tick. Instead, match by text among tracks at a
        similar height that were not matched this tick (or were, but moved).
        """
        current = {b.track_id for b in boxes}
        for b in boxes:
            if not b.text or len(normalize(b.text)) < 2:
                continue
            tr = self.tracks.get(b.track_id)
            if tr is None:
                continue
            for other in self.tracks.values():
                if other.id == tr.id or other.text is None:
                    continue
                if other.id in current and other.last_seen == t:
                    continue  # another box visible in this same frame
                dt = t - other.last_seen
                if dt <= 0 or dt > self.ttl_s:
                    continue
                if abs(other.cy - b.cy) > 0.5 * max(b.h, 1) or not (0.6 < b.h / max(other.h, 1) < 1.6):
                    continue
                # where that text was last seen (history holds the trimmed box, rect the detected one)
                _, ocx, _, ow, otrim, ocut, _ = other.history[-1] if other.history else (
                    0, other.cx, 0, other.rect[2] - other.rect[0], False, False, None)
                if ocut:
                    if tr.first_seen <= other.last_seen:
                        continue  # both were on screen at once, so this isn't that one
                    # A moment ago something in this row was cut off by the edge of the video. Even if
                    # too little of it was in view to tell that it's this text, look at it twice.
                    begins_like_it = self._head_of(other.text, b.text)
                    if begins_like_it or b.x1 >= self._near_edge:
                        b.features["cut"] = 1.0
                    if not begins_like_it:
                        continue
                elif not is_same(other.text, b.text, self.same_threshold):
                    continue
                vx = (b.cx - ocx) / dt
                if (self._comes_in(ocx, ow, b.cx, b.w, dt, b.h) if ocut else
                        self._is_scroll(b.cx - ocx, dt, b.w, ow, b.h, loose=otrim or b.trim is not None)):
                    tr.vx = vx
                    tr.moving, tr.came_in = True, ocut
                    self.slides.append(t)
                    tr.moving_hits = other.moving_hits + 1
                    tr.content_since = min(tr.content_since, other.content_since)
                    other.missed = self.MAX_MISSED  # superseded by tr; dropped next pass
                break
        at_rest = {tr.id for tr in self.tracks.values() if tr.moving and tr.last_seen == t and self._at_rest(tr)}
        # also catch slow drift inside a single IoU-matched track
        for b in boxes:
            tr = self.tracks.get(b.track_id)
            if tr is None or len(tr.history) < 2:
                continue
            if tr.came_in and at_rest == {tr.id}:
                # Danmaku goes on moving: this was a caption being typed out towards the left. (Unless
                # other danmaku has stopped too: then the video is paused.)
                tr.moving, tr.came_in, tr.moving_hits, tr.vx = False, False, 0, 0.0
                for n in [n for n in self.moving_mem if self._head_of(n, tr.text)]:
                    del self.moving_mem[n]  # it, and the parts of it that were read on the way
                b.flags.discard("moving")
                continue
            if tr.moving:
                continue
            # compare with the most recent sightings at least MOVED_AFTER_S back, until one shows it has moved
            # or is SLOW_AFTER_S back (not the first one: its width then can differ)
            t1, x1, y1, w1, k1, _, s1 = tr.history[-1]
            for t0, x0, y0, w0, k0, cut, s0 in reversed(list(tr.history)[:-1]):
                if t1 - t0 >= self.MOVED_AFTER_S:
                    scrolls = self._is_scroll(x1 - x0, t1 - t0, w1, w0, tr.h, loose=k0 or k1)
                    comes_in = (not scrolls and cut and self._head_of(s0, s1)
                                and self._comes_in(x0, w0, x1, w1, t1 - t0, tr.h))
                    if abs(y1 - y0) < 0.5 * max(tr.h, 1) and (scrolls or comes_in):
                        tr.vx, tr.moving, tr.came_in = (x1 - x0) / (t1 - t0), True, comes_in
                        self.slides.append(t)
                        break
                    if t1 - t0 >= self.SLOW_AFTER_S:
                        break

    def _is_scroll(self, dx: float, dt: float, w_now: float, w_before: float, h: float, loose: bool = False) -> bool:
        """Danmaku scroll right-to-left at a steady speed, and the same text keeps the same width.
        A subtitle whose detected box wobbles (edges picking up a bracket or not, shaking or zooming
        animation, typewriter reveal) changes width, moves little relative to its size, or moves
        right, and must not count as moving."""
        if dt <= 0 or dx >= 0:
            return False
        # A box cut down to its Chinese part (see OcrEngine._trim_mixed) changes width with the
        # reading ("细节" / "细节：" in a scrolling English danmaku), so allow more there; the
        # both-edges test below still keeps a caption from counting as moving.
        lo, hi = (0.6, 1.6) if loose else (0.85, 1.18)
        if not (lo <= w_now / max(w_before, 1.0) <= hi):
            return False
        # Both edges must move left. When danmaku runs into or out of the end of a caption's box,
        # only that edge moves (the box grows or shrinks on one side) and the centre shifts.
        both_edges = -dx - abs(w_now - w_before) / 2
        return both_edges >= max(self.danmaku_min_px_per_s * dt, 0.5 * max(h, 1.0))

    def _comes_in(self, cx_before: float, w_before: float, cx: float, w: float, dt: float, h: float) -> bool:
        """Danmaku coming in from the right, last seen cut off there by the edge of the video: its left
        edge moves left while its box still gets wider, so _is_scroll doesn't see it. A caption that
        reaches the edge stays where it is. One that ends there and is typed out looks just the same
        until it is complete: see _at_rest."""
        left = (cx - w / 2) - (cx_before - w_before / 2)
        right = (cx + w / 2) - (cx_before + w_before / 2)
        return dt > 0 and -left >= max(self.danmaku_min_px_per_s * dt, 0.5 * max(h, 1.0)) and right < 0.5 * h

    @staticmethod
    def _head_of(part: str | None, whole: str | None) -> bool:
        """``part`` reads like the start of ``whole``: danmaku comes in with its first character first.
        (The last one in view is cut through, and often misread.) One character says too little."""
        p, w = normalize(part), normalize(whole)
        return len(p) >= 2 and len(w) >= 2 and shared_share(p, w[:len(p)]) >= Tracker.SAME_LINE_SHARE

    @staticmethod
    def _at_rest(tr: Track) -> bool:
        """The box is where it was the last time."""
        if len(tr.history) < 2:
            return False
        (_, x0, _, w0, *_), (_, x1, _, w1, *_) = tr.history[-2], tr.history[-1]
        return max(abs((x1 - w1 / 2) - (x0 - w0 / 2)), abs((x1 + w1 / 2) - (x0 + w0 / 2))) < 0.25 * max(tr.h, 1.0)

    def _slot_for(self, b: TextBox, t: float) -> Slot:
        for s in self.slots:
            if abs(s.cy - b.cy) < 0.6 * max(b.h, s.h) and 0.6 < b.h / max(s.h, 1) < 1.6 and abs(s.cx - b.cx) < max(b.w, 60) * 0.5:
                s.cx = 0.8 * s.cx + 0.2 * b.cx
                s.cy = 0.8 * s.cy + 0.2 * b.cy
                s.h = 0.8 * s.h + 0.2 * b.h
                s.last_seen = t
                return s
        s = Slot(cx=b.cx, cy=b.cy, h=b.h, last_seen=t)
        self.slots.append(s)
        return s
