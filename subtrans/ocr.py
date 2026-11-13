"""RapidOCR wrapper.

Two ways to run:

* ``full``      - RapidOCR's own det -> cls -> rec pipeline on the whole frame.
* ``two_stage`` - detection on the (optionally downscaled) frame, then the caller
                  decides which boxes are worth recognizing and passes them to
                  :meth:`OcrEngine.recognize`. Recognition crops come from the
                  full-resolution frame, so small downscaling for detection is
                  harmless for large subtitle text.

The two-stage path uses RapidOCR's internal model loaders (``_load_det_model`` /
``_load_rec_model``), which is why rapidocr is pinned in requirements.txt. If those
internals are missing, we fall back to the full pipeline.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .dedupe import chinese_span, cjk_count, has_cjk, normalize

log = logging.getLogger(__name__)

NO_SPIN = ("session.intra_op.allow_spinning", "0")
_spin_off = False


def _stop_spinning() -> None:
    """Let onnxruntime's worker threads sleep while they wait for work instead of spinning.

    By default each thread keeps a core busy for a while after its share of a step is done. The text
    finder and the reader each have their own pool, so one pool spins while the other model runs, and
    spinning threads take cores from the local translation model. On a danmaku recording with 4
    threads, turning it off kept scans as fast (570 ms against 590 ms) with 37% less CPU per scan, and
    Qwen translated about 20% faster while scans ran. RapidOCR has no setting for this, so its
    session-options builder is wrapped, once."""
    global _spin_off
    if _spin_off:
        return
    try:
        from rapidocr.inference_engine.onnxruntime.main import OrtInferSession

        make_opts = OrtInferSession._init_sess_opts
    except (ImportError, AttributeError) as e:
        log.warning("could not turn off onnxruntime thread spinning (%s); OCR will use more CPU", e)
        return

    def opts(cfg: Any) -> Any:
        o = make_opts(cfg)
        o.add_session_config_entry(*NO_SPIN)
        return o

    OrtInferSession._init_sess_opts = staticmethod(opts)
    _spin_off = True


@dataclass
class TextBox:
    """One detected text line, in capture-frame pixel coordinates."""

    poly: np.ndarray  # (4, 2) float32: tl, tr, br, bl
    det_score: float = 1.0
    text: str | None = None  # None = not recognized this frame
    rec_score: float = 0.0
    # Filled in by the tracker / scorer:
    track_id: int | None = None
    flags: set[str] = field(default_factory=set)
    score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    # (start, end) fractions of the detected width kept after cutting English danmaku off a
    # Chinese line (see OcrEngine.recognize); None = the box is as detected
    trim: tuple[float, float] | None = None
    raw_text: str | None = None  # the reading before that cleanup (ignore patterns look at it)
    min_conf: float | None = None  # lowest per-character confidence among its Chinese characters
    _bc: tuple | None = field(default=None, repr=False, compare=False)  # (poly, x0, y0, x1, y1) cache

    def apply_trim(self, f0: float, f1: float) -> None:
        """Narrow the box to the part between fractions f0..f1 of its width."""
        tl, tr, br, bl = self.poly
        self.poly = np.array([tl + (tr - tl) * f0, tl + (tr - tl) * f1,
                              bl + (br - bl) * f1, bl + (br - bl) * f0], dtype=np.float32)
        self.trim = (f0, f1)

    @property
    def vertical(self) -> bool:
        """Text written top to bottom: a tall, narrow box (read rotated, see crop_poly)."""
        return self.h >= VERTICAL_RATIO * self.w

    @property
    def text_h(self) -> float:
        """Height of the characters themselves. Usually the box height, but a box can hold a few
        small characters in a tall box (a trimmed box that also held danmaku lines, a watermark
        detected with extra margin). Chinese characters are about as wide as they are tall, so
        the width per character caps it."""
        if self.vertical:
            # characters are stacked: each is about as tall as the column is wide
            n = len(normalize(self.text)) if self.text else 0
            return min(self.w, 1.25 * self.h / n) if n >= 2 else self.w
        g = self.features.get("glyph")
        if not g and self.text:
            n_all = len(normalize(self.text))
            n_cjk = cjk_count(self.text)
            n = n_cjk + 0.5 * max(0, n_all - n_cjk)
            if n_cjk >= 2 and n >= 2:
                g = self.w / n
        return min(self.h, 1.25 * g) if g else self.h

    def _bounds(self) -> tuple:
        # Box edges are read thousands of times per scan (matching boxes to tracks); numpy
        # min/max on a 4x2 array is slow at that rate, so compute them once per polygon.
        p = self.poly
        bc = self._bc
        if bc is None or bc[0] is not p:
            bc = self._bc = (p, float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
        return bc

    @property
    def x0(self) -> float:
        return self._bounds()[1]

    @property
    def x1(self) -> float:
        return self._bounds()[3]

    @property
    def y0(self) -> float:
        return self._bounds()[2]

    @property
    def y1(self) -> float:
        return self._bounds()[4]

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return int(self.x0), int(self.y0), int(self.x1), int(self.y1)


VERTICAL_RATIO = 1.5  # a box this many times taller than wide holds vertical text


def crop_poly(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Perspective-crop a text quadrilateral (same approach RapidOCR uses)."""
    pts = poly.astype(np.float32)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(pts, dst)
    out = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if out.shape[0] / max(out.shape[1], 1) >= VERTICAL_RATIO:  # vertical text: rotate like RapidOCR does
        out = np.rot90(out)
    return np.ascontiguousarray(out)


def crop_hash(img: np.ndarray, poly: np.ndarray) -> int:
    """Cheap 64-bit difference hash of a text box's pixels (axis-aligned crop)."""
    x0, y0 = np.maximum(poly.min(axis=0).astype(int), 0)
    x1, y1 = poly.max(axis=0).astype(int)
    patch = img[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)]
    if patch.size == 0:
        return 0
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(patch, (17, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


class OcrEngine:
    def __init__(
        self,
        det_limit_side_len: int = 1280,
        det_limit_type: str = "max",
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.6,
        text_score: float = 0.5,
        threads: int = 0,
        use_directml: bool = False,
        log_level: str = "warning",
        trim_mixed_lines: bool = True,
        rec_batch_num: int = 1,
    ) -> None:
        from rapidocr import RapidOCR  # imported lazily: slow-ish import

        _stop_spinning()
        params: dict[str, Any] = {
            "Global.log_level": log_level,
            "Global.text_score": text_score,
            "Global.use_cls": False,  # screen text is never upside down
            "Det.limit_side_len": det_limit_side_len,
            "Det.limit_type": det_limit_type,
            "Det.box_thresh": box_thresh,
            "Det.unclip_ratio": unclip_ratio,
            "Rec.rec_batch_num": max(1, int(rec_batch_num)),
        }
        if threads and threads > 0:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        if use_directml:
            params["EngineConfig.onnxruntime.use_dml"] = True
        self.text_score = text_score
        self.trim_mixed_lines = trim_mixed_lines
        self.engine = RapidOCR(params=params)
        self._two_stage_ok = hasattr(self.engine, "_load_det_model") and hasattr(self.engine, "_load_rec_model")
        if not self._two_stage_ok:
            log.warning("RapidOCR internals changed; two-stage OCR unavailable, using full pipeline")
        self.last_timings: dict[str, float] = {}

    @property
    def two_stage_available(self) -> bool:
        return self._two_stage_ok

    # ------------------------------------------------------------------ full
    def full(self, frame_bgr: np.ndarray) -> list[TextBox]:
        t0 = time.perf_counter()
        res = self.engine(frame_bgr, use_cls=False)
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        out: list[TextBox] = []
        if boxes is not None and txts is not None and len(txts):
            for poly, txt, sc in zip(boxes, txts, res.scores):
                out.append(TextBox(poly=np.asarray(poly, dtype=np.float32), text=txt, rec_score=float(sc)))
        self.last_timings = {"full": time.perf_counter() - t0}
        return out

    # ------------------------------------------------------------- two stage
    def detect(self, frame_bgr: np.ndarray) -> list[TextBox]:
        if not self._two_stage_ok:
            return self.full(frame_bgr)
        t0 = time.perf_counter()
        det = self.engine._load_det_model()(frame_bgr)
        self.last_timings = {"det": time.perf_counter() - t0}
        if det.boxes is None or len(det.boxes) == 0:
            return []
        scores = det.scores if det.scores is not None else [1.0] * len(det.boxes)
        return [TextBox(poly=np.asarray(b, dtype=np.float32), det_score=float(s)) for b, s in zip(det.boxes, scores)]

    def recognize(self, frame_bgr: np.ndarray, boxes: Sequence[TextBox]) -> None:
        """Recognize ``boxes`` in place (sets .text / .rec_score)."""
        if not boxes:
            return
        t0 = time.perf_counter()
        from rapidocr.ch_ppocr_rec import TextRecInput

        crops = [crop_poly(frame_bgr, b.poly) for b in boxes]
        rec = self.engine._load_rec_model()(TextRecInput(img=crops, return_word_box=self.trim_mixed_lines))
        txts = rec.txts or ()
        scores = rec.scores or ()
        words = getattr(rec, "word_results", None) or ()
        for i, (b, t, s) in enumerate(zip(boxes, txts, scores)):
            s = float(s)
            b.text = t.strip() if s >= self.text_score else ""
            b.rec_score = s
            # A misread character usually has low confidence (a caption still animating in),
            # so a later, surer reading of the same line can replace it (SubtitleState).
            confs = getattr(words[i], "confs", None) if i < len(words) else None
            if b.text and confs is not None and len(confs) == len(t):
                cj = [float(c) for ch, c in zip(t, confs) if has_cjk(ch)]
                b.min_conf = min(cj) if cj else None
            if b.text and self.trim_mixed_lines and i < len(words):
                self._trim_mixed(b, t, words[i], crops[i])
        self.last_timings["rec"] = time.perf_counter() - t0
        self.last_timings["rec_n"] = len(boxes)

    @staticmethod
    def _trim_mixed(b: TextBox, raw: str, info: Any, crop: np.ndarray) -> None:
        """Danmaku drawn across a caption gets detected as one box with the caption, so the
        reading mixes English danmaku into the Chinese line and the box's edges move with the
        danmaku. Keep only the Chinese part: set the cleaned text and narrow the box to where
        those characters are (CTC column positions from the recogniser)."""
        span = chinese_span(raw)
        if span is None:
            return
        cleaned, start, end = span
        b.raw_text, b.text = b.text, cleaned
        if not cleaned:
            return
        if crop.shape[0] > crop.shape[1] or not getattr(info, "line_txt_len", 0):
            return  # vertical text was rotated for recognition; positions don't map back simply
        chars = [c for word in info.words for c in word]
        cols = [c for col in info.word_cols for c in col]
        if "".join(chars) != "".join(raw.split()) or len(cols) != len(chars):
            return
        # position (fraction of the width) of each non-space character of raw
        xs: dict[int, float] = {}
        k = 0
        for j, ch in enumerate(raw):
            if not ch.isspace():
                xs[j] = (cols[k] + 0.5) / info.line_txt_len
                k += 1
        inside = [j for j in range(start, end) if j in xs]
        if not inside:
            return
        ch_w, ch_h = crop.shape[1], crop.shape[0]
        pad = 0.55 * ch_h / max(ch_w, 1)
        # Only cut a side where something was actually read beyond the Chinese part. Glyphs the
        # recogniser skipped at the ends ("……)", "！）") are still part of the caption, and the
        # box must keep covering them.
        f0 = max(0.0, xs[inside[0]] - pad) if raw[:start].strip() else 0.0
        f1 = min(1.0, xs[inside[-1]] + pad) if raw[end:].strip() else 1.0
        if f1 - f0 < 0.97:
            b.apply_trim(f0, f1)
        # character size from the spacing of neighbouring Chinese characters
        cjk = [j for j in inside if has_cjk(raw[j])]
        gaps = [(xs[q] - xs[p]) * ch_w for p, q in zip(cjk, cjk[1:]) if q == p + 1]
        if gaps:
            b.features["glyph"] = float(np.median(gaps))

    def warmup(self) -> None:
        img = np.full((96, 320, 3), 255, np.uint8)
        cv2.putText(img, "warmup 123", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        if self._two_stage_ok:
            boxes = self.detect(img)
            self.recognize(img, boxes or [TextBox(poly=np.array([[0, 0], [320, 0], [320, 96], [0, 96]], np.float32))])
        else:
            self.full(img)


def bgra_to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) if img.ndim == 3 and img.shape[2] == 4 else img


def boxes_in_rect(boxes: Iterable[TextBox], rect: tuple[int, int, int, int]) -> list[TextBox]:
    x0, y0, x1, y1 = rect
    return [b for b in boxes if b.cx >= x0 and b.cx <= x1 and b.cy >= y0 and b.cy <= y1]
