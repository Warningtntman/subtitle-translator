"""Subtitle heuristics: score every text box, pick (and merge) the subtitle lines.

All weights / thresholds come from ``HeuristicsCfg`` (``heuristics:`` in config.yaml).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import HeuristicsCfg
from .dedupe import cjk_ratio, has_cjk, is_interjection, normalize, strip_latin_noise
from .ocr import TextBox
from .tracker import memory_coverage

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1

EXCLUDED = -99.0


def _touches(b: TextBox, r: tuple[int, int, int, int]) -> bool:
    """Does the box overlap rect ``r`` (an already picked caption)?"""
    return b.x0 < r[2] and b.x1 > r[0] and b.y0 < r[3] and b.y1 > r[1]


@dataclass
class SubtitlePick:
    text: str  # what gets translated (CJK lines only, if configured)
    lines: list[str]  # all merged line texts, top to bottom
    rect: tuple[int, int, int, int]  # union of the lines, frame coords (x0, y0, x1, y1)
    score: float
    indices: list[int]  # indices into the boxes list
    line_height: float
    conf: float | None = None  # lowest character confidence over the caption's lines

    @property
    def cx(self) -> float:
        return (self.rect[0] + self.rect[2]) / 2

    @property
    def cy(self) -> float:
        return (self.rect[1] + self.rect[3]) / 2


Prev = "SubtitlePick | list[SubtitlePick] | None"


class Scorer:
    def __init__(self, cfg: HeuristicsCfg) -> None:
        self.cfg = cfg
        self.pending_text: str | None = None
        self._patterns = [self._compile(p) for p in cfg.ignore_patterns]
        # texts seen as small text in the video's top corners (watermarks): how many scans
        self._corner_texts: dict[str, int] = {}

    @staticmethod
    def _compile(pattern: str) -> re.Pattern:
        try:
            return re.compile(pattern)
        except re.error as e:
            raise ValueError(f"config.yaml, heuristics.ignore_patterns: {pattern!r} is not a valid pattern ({e})") from e

    # ------------------------------------------------------------ features
    def _geometry(self, b: TextBox, ref: Rect, locked: bool) -> dict[str, float]:
        c = self.cfg
        rx0, ry0, rx1, ry1 = ref
        rw, rh = max(rx1 - rx0, 1.0), max(ry1 - ry0, 1.0)
        f: dict[str, float] = {}
        dx = abs(b.cx - (rx0 + rx1) / 2) / rw
        f["center"] = max(0.0, 1.0 - dx / max(c.center_tolerance, 1e-6))
        if locked:
            f["vpos"] = 1.0
            f["inside"] = 1.0
        else:
            y = (b.cy - ry0) / rh
            f["vpos"] = 0.0 if (y < 0 or y > 1) else math.exp(-(((y - c.preferred_y) / c.vpos_sigma) ** 2))
            f["inside"] = 1.0 if (rx0 <= b.cx <= rx1 and ry0 <= b.cy <= ry1) else 0.0
        # subtitles need BOTH: centred and low. Geometric mean so one alone doesn't score.
        f["position"] = math.sqrt(f["center"] * f["vpos"])
        # in locked mode the reference is a thin band, so size is judged against the band's width;
        # a vertical caption's character size is the column's width, not its height
        hf = (b.w if b.vertical else b.h) / (rw * 9 / 16 if locked else rh)
        if c.min_height_frac <= hf <= c.max_height_frac:
            f["size"] = 1.0
        elif hf < c.min_height_frac:
            f["size"] = (hf / c.min_height_frac) ** 2
        else:
            f["size"] = c.max_height_frac / hf
        return f

    def _hysteresis(self, b: TextBox, prev: Prev, ref: Rect) -> float:
        """1 if the box is where a caption was picked last time (any of them), else 0."""
        if prev is None:
            return 0.0
        rw = max(ref[2] - ref[0], 1.0)
        for p in (prev if isinstance(prev, list) else [prev]):
            near_y = p.rect[1] - 0.5 * p.line_height <= b.cy <= p.rect[3] + 0.5 * p.line_height
            if near_y and abs(b.cx - p.cx) < 0.25 * rw:
                return 1.0
        return 0.0

    def matches_ignore(self, text: str) -> bool:
        t = text.strip()
        too_short = len(normalize(t)) < 2 and not is_interjection(t)  # stray glyphs, icons; "唔……" is fine
        return too_short or any(p.search(t) for p in self._patterns)

    def _combine(self, f: dict[str, float]) -> float:
        w = self.cfg.weights
        return sum(w.get(k, 0.0) * v for k, v in f.items())

    # ------------------------------------------------------------ public
    def prescore(self, boxes: list[TextBox], ref: Rect, prev: Prev, locked: bool = False,
                 alt_ref: Rect | None = None) -> None:
        """Geometry-only score, used to decide which boxes are worth recognizing.
        With ``alt_ref`` (the whole frame), a box ranks by the better of the two references,
        so a wrong video-area estimate can't hide the real subtitle from recognition."""
        for b in boxes:
            best = -1e9
            for r in (ref, alt_ref) if alt_ref is not None else (ref,):
                f = self._geometry(b, r, locked)
                f["hysteresis"] = self._hysteresis(b, prev, r)
                f["cjk"] = 0.5
                f["conf"] = 0.5
                best = max(best, self._combine(f))
            b.score = best

    def score(self, boxes: list[TextBox], ref: Rect, prev: Prev, locked: bool = False,
              video_known: bool = False) -> SubtitlePick | None:
        """The single best caption (see score_all)."""
        picks = self.score_all(boxes, ref, prev, locked, video_known, max_captions=1)
        return picks[0] if picks else None

    def score_all(self, boxes: list[TextBox], ref: Rect, prev: Prev, locked: bool = False,
                  video_known: bool = False, max_captions: int | None = None,
                  quick: bool = False) -> list[SubtitlePick]:
        """Score every box and return the captions on screen, best first (at most
        ``max_captions``, default from the config). ``prev``: the last picks, for hysteresis.
        ``quick``: no danmaku around, so a caption doesn't have to be seen twice first."""
        c = self.cfg
        assembling = self._assembling(boxes) if quick else set()
        for bi, b in enumerate(boxes):
            if not b.text:
                b.score = EXCLUDED
                b.flags.add("unread" if b.text is None else "empty")
                continue
            if "moving" in b.flags:
                b.score = EXCLUDED
                continue
            f = self._geometry(b, ref, locked)
            f["hysteresis"] = self._hysteresis(b, prev, ref)
            f["cjk"] = cjk_ratio(b.text)
            f["conf"] = b.rec_score
            distinct = b.features.get("slot_distinct", 1.0)
            f["changing"] = min(1.0, max(0.0, (distinct - 1.0) / 2.0))
            # Text memory (see Tracker): mostly made of remembered danmaku / static page text.
            # Exempt: an established subtitle spot (danmaku often quotes the subtitle line).
            if "known_moving" in b.flags and distinct < 3:
                b.flags.add("moving")
                b.score = EXCLUDED
                continue
            if "known_static" in b.flags and distinct < 3:
                b.flags.add("static")
                b.score = EXCLUDED
                continue
            if self._in_logo_corner(b, ref, locked):
                if video_known:  # before that the "corners" are the screen's: tab titles, nav bars
                    self._remember_corner(b.text)
                b.flags.add("corner")
                b.score = EXCLUDED
                continue
            if video_known and self._known_corner_text(b, ref, locked):
                # the watermark again, in a box made taller by danmaku passing through it
                b.flags.add("corner")
                b.score = EXCLUDED
                continue
            if "static" in b.flags:
                # A spot that has shown several different texts is a subtitle spot even if the
                # current line has been up a while (e.g. video paused): only a light penalty.
                f["static"] = 1.0 if distinct <= 1 else 0.25
            if self.matches_ignore(b.text) or (b.raw_text and self.matches_ignore(b.raw_text)):
                f["pattern"] = 1.0
                b.flags.add("pattern")
            b.features.update({k: round(v, 3) for k, v in f.items()})
            b.score = self._combine(f)
            # A box seen only once could be danmaku that hasn't moved yet. Wait one more tick,
            # unless it's where the last subtitle was (a new line replacing the previous one).
            # quick (no danmaku): no second look needed, except in the top corners, where a one-off
            # misread of the channel watermark or logo would otherwise get through, and for an
            # unsure reading (text still fading in is often misread)
            wait = not quick or self._in_corner_zone(b, ref) or bi in assembling or b.rec_score < c.quick_min_conf \
                or "cut" in b.features  # at the right edge of the video: a danmaku coming in, maybe
            if c.confirm_new_boxes and wait and b.features.get("hits", 2) < 2 and f["hysteresis"] == 0:
                b.flags.add("new")

        # The best box may still be waiting for its second sighting. Expose its text so the
        # translator can start early; by the time it's confirmed the translation is cached.
        self.pending_text = None
        pending_i = None
        scored = [i for i, b in enumerate(boxes) if b.score > EXCLUDED]
        if scored:
            ti = max(scored, key=lambda i: boxes[i].score)
            top = boxes[ti]
            if "new" in top.flags and top.score >= c.min_score and has_cjk(top.text):
                self.pending_text = strip_latin_noise(top.text) if c.translate_only_cjk_lines else top.text
                pending_i = ti
        if self.pending_text is None:
            # an off-centre caption seen for the first time: start translating it now too
            first = [i for i, b in enumerate(boxes) if b.score > EXCLUDED and b.features.get("hits", 2) < 2]
            j = self._offcenter_caption(boxes, first, ref, video_known, locked, first_sighting=True) if first else None
            if j is not None and has_cjk(boxes[j].text):
                t = boxes[j].text
                self.pending_text = strip_latin_noise(t) if c.translate_only_cjk_lines else t
                pending_i = j

        candidates = [i for i, b in enumerate(boxes) if b.score > EXCLUDED and "new" not in b.flags]
        n_max = max(1, c.max_captions if max_captions is None else max_captions)
        rx0, ry0, rx1, ry1 = ref
        picks: list[SubtitlePick] = []
        used: set[int] = set()
        while candidates and len(picks) < n_max:
            # Further captions need the video area (or a locked region): before it's known, page
            # text near the bottom of the screen could pass for a second caption.
            if picks and not (video_known or locked):
                break
            covered = [p.rect for p in picks]
            pool_c = [i for i in candidates if i not in used and not any(_touches(boxes[i], r) for r in covered)]
            if picks and video_known:
                pool_c = [i for i in pool_c if rx0 <= boxes[i].cx <= rx1 and ry0 <= boxes[i].cy <= ry1]
            if not pool_c:
                break
            best_i = max(pool_c, key=lambda i: boxes[i].score)
            if boxes[best_i].score < c.min_score:
                best_i = self._offcenter_caption(boxes, pool_c, ref, video_known, locked, first_sighting=quick)
                if best_i is None:
                    break
                boxes[best_i].flags.add("offcenter")
            group = [best_i]
            if c.merge_lines:
                # 'new' fragments may join, but not pieces of a line still fading in (quick mode):
                # the caption is shown without that line, and with it once it has fully appeared
                pool = [i for i, b in enumerate(boxes) if b.score > EXCLUDED and i not in used and i not in assembling]
                if video_known and rx0 <= boxes[best_i].cx <= rx1:  # the page beside the video isn't part of it
                    pool = [i for i in pool if boxes[i].x0 < rx1 and boxes[i].x1 > rx0]
                group = self._merge(boxes, best_i, pool, ref)
            used.update(group)
            pick = self._build_pick(boxes, group, boxes[best_i].score)
            if pick is not None:
                picks.append(pick)
        # Shown on this very scan (quick mode, or merged into a caption): translating that one line
        # on its own as well would only compete with the whole caption's translation.
        if pending_i is not None and any(pending_i in p.indices for p in picks):
            self.pending_text = None
        return picks

    def _build_pick(self, boxes: list[TextBox], group: list[int], score: float) -> SubtitlePick | None:
        c = self.cfg
        lines = self._lines(boxes, group)
        if c.translate_only_cjk_lines:
            # English danmaku words read into a Chinese line go too (the OCR usually cuts them off
            # already; this covers full-frame OCR mode and lines joined from several boxes)
            used = [ln for ln in (strip_latin_noise(ln) for ln in lines) if has_cjk(ln)]
        else:
            used = lines
        text = " ".join(used).strip()
        if not text:
            return None
        for i in group:
            boxes[i].flags.add("subtitle")
        x0 = min(boxes[i].x0 for i in group)
        y0 = min(boxes[i].y0 for i in group)
        x1 = max(boxes[i].x1 for i in group)
        y1 = max(boxes[i].y1 for i in group)
        lh = sorted((boxes[i].w if boxes[i].vertical else boxes[i].h) for i in group)[len(group) // 2]
        # The caption's own trailing / leading punctuation ("……)", "！）") is often detected as a
        # separate box that reads as nothing. It isn't text worth translating, but the overlay
        # has to cover it, so the caption's area takes it in.
        for _ in range(2):
            for j, o in enumerate(boxes):
                if j in group or o.text is None or normalize(o.text) or "moving" in o.flags:
                    continue
                if not (y0 <= o.cy <= y1 and 0.25 * lh <= o.h <= 1.2 * lh):
                    continue
                if o.w > 2 * lh or o.raw_text:
                    continue  # an English danmaku beside it, whose text was cleaned away
                if -0.2 * lh <= o.x0 - x1 <= 1.0 * lh:
                    x1 = max(x1, o.x1)
                elif -0.2 * lh <= x0 - o.x1 <= 1.0 * lh:
                    x0 = min(x0, o.x0)
        confs = [boxes[i].min_conf for i in group if boxes[i].min_conf is not None]
        return SubtitlePick(text=text, lines=lines, rect=(int(x0), int(y0), int(x1), int(y1)),
                            score=score, indices=group, line_height=lh, conf=min(confs) if confs else None)

    @staticmethod
    def _assembling(boxes: list[TextBox]) -> set[int]:
        """New pieces of a line that is still fading in: another new piece sits on the same row a
        short gap away (too far apart to be joined). In quick mode these still wait a scan, so a
        caption caught mid-fade isn't shown as fragments ("不要说这" ... "的话！")."""
        fresh = [i for i, b in enumerate(boxes) if b.text and b.features.get("hits", 2) < 2]
        out: set[int] = set()
        for i in fresh:
            a = boxes[i]
            for j in fresh:
                if j == i:
                    continue
                o = boxes[j]
                h = max(a.h, o.h, 1.0)
                same_row = min(a.y1, o.y1) - max(a.y0, o.y0) > 0.5 * min(a.h, o.h) and 0.7 < a.h / max(o.h, 1) < 1.4
                gap = max(o.x0 - a.x1, a.x0 - o.x1)
                if same_row and 1.2 * h < gap <= 4 * h:
                    out.add(i)
                    break
        return out

    @staticmethod
    def _in_corner_zone(b: TextBox, ref: Rect) -> bool:
        """In the top-left / top-right of the video, where watermarks and channel logos sit."""
        rx0, ry0, rx1, ry1 = ref
        x, y = (b.cx - rx0) / max(rx1 - rx0, 1.0), (b.cy - ry0) / max(ry1 - ry0, 1.0)
        return 0 <= y < 0.18 and (x < 0.3 or x > 0.7)

    CORNER_SEEN = 3  # scans a corner text must be seen on before it's known
    CORNER_MAX = 50

    def forget_corners(self) -> None:
        """Another source or page: its watermark text is learnt again."""
        self._corner_texts.clear()

    def _remember_corner(self, text: str | None) -> None:
        n = normalize(text)
        if len(n) < 2:
            return
        self._corner_texts[n] = self._corner_texts.pop(n, 0) + 1  # re-insert: newest last
        while len(self._corner_texts) > self.CORNER_MAX:
            del self._corner_texts[next(iter(self._corner_texts))]

    def _known_corner_text(self, b: TextBox, ref: Rect, locked: bool) -> bool:
        """In a top corner of the video and made of a text seen there as a small watermark. The
        watermark's box keeps changing as danmaku crosses it, so it's never tracked long enough
        to count as static, and a danmaku line passing through can make it tall enough to pass
        for a caption."""
        if locked or not self._corner_texts or not self._in_corner_zone(b, ref):
            return False
        n = normalize(b.text)
        if len(n) < 2:
            return False
        known = {k: 0.0 for k, v in self._corner_texts.items() if v >= self.CORNER_SEEN}
        return memory_coverage(n, known) >= 0.75

    def _in_logo_corner(self, b: TextBox, ref: Rect, locked: bool) -> bool:
        """Small text in the top-left / top-right of the video: watermarks, channel logos, player
        buttons. Big captions placed there are still allowed."""
        if locked:
            return False
        rx0, ry0, rx1, ry1 = ref
        rw, rh = max(rx1 - rx0, 1.0), max(ry1 - ry0, 1.0)
        x, y = (b.cx - rx0) / rw, (b.cy - ry0) / rh
        return 0 <= y < 0.18 and (x < 0.3 or x > 0.7) and b.text_h / rh < self.cfg.corner_max_height_frac

    def _offcenter_caption(self, boxes: list[TextBox], candidates: list[int], ref: Rect, video_known: bool,
                           locked: bool, first_sighting: bool = False) -> int | None:
        """Animations often put captions next to the speaker instead of bottom-centre. When no
        normal subtitle qualifies, accept large Chinese text inside the detected video area that
        isn't static page text, danmaku, or a watermark in a top corner."""
        c = self.cfg
        if not c.offcenter_captions or not video_known or locked:
            return None
        rx0, ry0, rx1, ry1 = ref
        rw, rh = max(rx1 - rx0, 1.0), max(ry1 - ry0, 1.0)
        best_i, best_s = None, -1e9
        for i in candidates:
            b = boxes[i]
            if b.flags & {"pattern", "moving"}:
                continue
            if "static" in b.flags and b.features.get("slot_distinct", 1.0) < 3:
                continue  # page text (where captions change, it is one that stays up: a paused video)
            # The bar here is low, so always wait for a second sighting (danmaku that hasn't moved
            # yet, a scrap of fading text), even right where the last caption was.
            # (first_sighting=True: quick mode, or looking for one to translate early; the top
            # corners, where watermarks sit, still wait for a second look)
            if b.features.get("hits", 2) < 2 and (not first_sighting or self._in_corner_zone(b, ref)
                                                    or b.rec_score < c.quick_min_conf or "cut" in b.features):
                continue
            x, y = (b.cx - rx0) / rw, (b.cy - ry0) / rh
            if not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            n = len(normalize(b.text))
            th = b.text_h
            big = th / rh >= 2 * c.offcenter_min_height_frac  # short exclamations ("博士？！") are drawn big
            # a lone exclamation ("唔……") counts when it's drawn as big as a caption
            short_ok = big and is_interjection(b.text)
            if th / rh < c.offcenter_min_height_frac or (n < (2 if big else 3) and not short_ok)                     or cjk_ratio(b.text) < 0.6:
                continue
            # big is normal for a stylised caption, so size counts fully once it's tall enough
            s = 1.0 + b.features.get("cjk", 0) + 0.5 * b.rec_score \
                + 1.5 * b.features.get("changing", 0) + 0.75 * b.features.get("hysteresis", 0)
            if s >= c.offcenter_min_score and s > best_s:
                best_i, best_s = i, s
        return best_i

    @staticmethod
    def _lines(boxes: list[TextBox], group: list[int]) -> list[str]:
        """Group boxes into text lines (top to bottom), joining same-line pieces left to right, and
        columns of vertical text right to left."""
        rows: list[list[int]] = []
        for i in sorted(group, key=lambda j: boxes[j].cy):
            b = boxes[i]
            for row in rows:
                r = boxes[row[0]]
                if min(b.y1, r.y1) - max(b.y0, r.y0) > 0.5 * min(b.h, r.h):
                    row.append(i)
                    break
            else:
                rows.append([i])
        out = []
        for row in rows:
            columns = all(boxes[i].vertical for i in row)
            parts = [boxes[i].text or "" for i in sorted(row, key=lambda j: boxes[j].x0, reverse=columns)]
            line = parts[0]
            for p in parts[1:]:
                # CJK joins directly; Latin words need a space
                line += ("" if (has_cjk(line[-1:]) or has_cjk(p[:1])) else " ") + p
            out.append(line)
        return out

    def _merge(self, boxes: list[TextBox], best_i: int, pool: list[int], ref: Rect) -> list[int]:
        """Add stacked lines (two-line / bilingual subtitles) and pieces of the same line that the
        detector split apart (e.g. where the player's progress bar crosses the subtitle)."""
        c = self.cfg
        rw = max(ref[2] - ref[0], 1.0)
        group = [best_i]
        others = sorted((i for i in pool if i != best_i), key=lambda i: abs(boxes[i].cy - boxes[best_i].cy))
        for i in others:
            o = boxes[i]
            if "pattern" in o.flags:
                continue
            gx0 = min(boxes[j].x0 for j in group)
            gx1 = max(boxes[j].x1 for j in group)
            gy0 = min(boxes[j].y0 for j in group)
            gy1 = max(boxes[j].y1 for j in group)
            gh = max(boxes[j].h for j in group)
            # the size of its characters, which gaps are measured in: a column is one character wide
            gs = max(boxes[j].w if boxes[j].vertical else boxes[j].h for j in group)
            if not (0.55 < o.h / max(gh, 1) < 1.8):
                continue
            same_row = any(min(o.y1, boxes[j].y1) - max(o.y0, boxes[j].y0) > 0.5 * min(o.h, boxes[j].h)
                           for j in group)
            if same_row:
                hgap = max(gx0 - o.x1, o.x0 - gx1)
                if hgap <= 1.2 * gs and has_cjk(o.text):
                    group.append(i)
                continue
            if len({round(boxes[j].cy / max(gh, 1)) for j in group}) >= c.max_lines:
                continue
            if o.score < c.min_score - 2.5:
                continue
            gx = sum(boxes[j].cx for j in group) / len(group)
            # stacked lines are centred, or left-aligned (captions placed beside a character)
            if abs(o.cx - gx) > 0.15 * rw and abs(o.x0 - gx0) > 0.6 * gh:
                continue
            gap = max(gy0 - o.y1, o.y0 - gy1)
            if gap > 0.8 * gs:
                continue
            group.append(i)
        return group
