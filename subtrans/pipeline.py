"""Background worker: capture -> diff -> OCR -> heuristics -> subtitle events.

Plain threading + callbacks (no Qt), so it also runs headless for --selftest.
The Qt app forwards the callbacks to the UI thread through signals.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .capture import Capturer, Rect
from .config import Config
from .engine import CaptionSlots, FrameResult, LockSampler, SubtitleEngine
from .ocr import OcrEngine

log = logging.getLogger(__name__)


@dataclass
class DebugBox:
    rect: tuple[int, int, int, int]  # screen physical px (x0, y0, x1, y1)
    text: str
    score: float
    kind: str  # subtitle | moving | static | pattern | unread | other


SubRect = tuple[int, int, int, int, float]  # x0, y0, x1, y1 (screen physical px), line height


@dataclass
class DebugSnapshot:
    capture_rect: Rect
    boxes: list[DebugBox] = field(default_factory=list)
    video_rect: tuple[int, int, int, int] | None = None
    lock_preview: Rect | None = None
    locked: bool = False
    timings: dict = field(default_factory=dict)
    ocr_ran: bool = True


def ocr_threads(cfg: Config) -> int:
    """OCR's thread count (0 = onnxruntime's default). With the local translator on the CPU, OCR
    and the model share it: 4 threads each measured best. On the GPU the model leaves the CPU to OCR."""
    shares_cpu = cfg.translate.backend == "local" and cfg.translate.local.gpu_layers <= 0
    return cfg.ocr.threads or (4 if shares_cpu else 0)


def make_ocr(cfg: Config, threads: int) -> OcrEngine:
    o = cfg.ocr
    ocr = OcrEngine(det_limit_side_len=o.det_limit_side_len, det_limit_type=o.det_limit_type,
                    box_thresh=o.box_thresh, unclip_ratio=o.unclip_ratio, text_score=o.text_score,
                    threads=threads, use_directml=o.use_directml, trim_mixed_lines=o.trim_mixed_lines,
                    rec_batch_num=o.rec_batch_num)
    ocr.warmup()
    return ocr


def _kind(flags: set[str]) -> str:
    for k in ("subtitle", "moving", "static", "pattern", "unread"):
        if k in flags:
            return k
    return "other"


class Pipeline:
    def __init__(self, cfg: Config, on_subtitle: Callable[[str, str, "SubRect | None", int], None],
                 on_debug: Callable[[DebugSnapshot], None] | None = None,
                 on_status: Callable[[str], None] | None = None,
                 on_prefetch: Callable[[str], None] | None = None) -> None:
        """on_subtitle(text, kind, rect, slot): kind 'new' = new subtitle text, 'clear' = hide.
        rect = (x0, y0, x1, y1, line_height) of the subtitle on screen, physical px. slot = which
        caption (several can be on screen at once, see heuristics.max_captions).
        on_prefetch(text): a line that will probably be the next subtitle (translate it early)."""
        self.cfg = cfg
        self.on_subtitle = on_subtitle
        self.on_prefetch = on_prefetch
        self.on_debug = on_debug or (lambda s: None)
        self.on_status = on_status or (lambda s: None)
        self.paused = False
        self.debug = False
        self._mask_rects: list[Rect] = []
        self._cmds: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self.ready = threading.Event()
        self.last_result: FrameResult | None = None

    # ------------------------------------------------------------- control
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            # the worker clears every caption on screen and forgets them, so after Resume the line
            # still showing is picked up (and translated, from the cache) again
            self._cmds.put("clear")

    def set_debug(self, on: bool) -> None:
        self.debug = on

    def lock(self) -> None:
        self._cmds.put("lock")

    def unlock(self) -> None:
        self._cmds.put("unlock")

    def reset(self) -> None:
        """Call after changing the capture source."""
        self._cmds.put("reset")

    def set_mask_rects(self, rects: list[Rect]) -> None:
        """Screen rects to black out before OCR (our own overlay, if capture exclusion failed)."""
        self._mask_rects = list(rects)

    @property
    def locked(self) -> bool:
        return bool(self.cfg.lock.locked_rect)

    # -------------------------------------------------------------- worker
    def _run(self) -> None:
        cfg = self.cfg
        self.on_status("loading OCR models...")
        try:
            threads = ocr_threads(cfg)
            ocr = make_ocr(cfg, threads)
        except Exception as e:  # noqa: BLE001
            log.exception("OCR init failed")
            self.on_status(f"OCR failed to start: {e}")
            return
        engine = SubtitleEngine(cfg, ocr)
        cap = Capturer(cfg.capture.method)
        state = CaptionSlots(cfg.subtitle)
        sampler = LockSampler(cfg.lock)
        last_rect: Rect | None = None
        last_desc = ""
        source_gone = False
        failures = 0
        self.ready.set()
        self.on_status("running")
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                try:
                    self._handle_commands(engine, cap, sampler, state)
                    if ocr_threads(cfg) != threads:  # the translator moved to or from the CPU in Settings
                        threads = self._reload_ocr(engine, threads)
                    if self.paused:
                        time.sleep(0.1)
                        continue
                    rect, src, desc, lock_on = cap.capture_rect(cfg.capture, cfg.lock, self.locked)
                    if desc != last_desc:
                        self.on_status(desc)
                        last_desc = desc
                    if rect is None:
                        if not source_gone:  # window closed or minimised: take its captions down
                            self._clear_all(state)
                            source_gone = True
                        time.sleep(0.5)
                        continue
                    source_gone = False
                    if rect != last_rect:
                        engine.reset()
                        last_rect = rect
                    cap.method = cfg.capture.method  # can change in Settings while running
                    frame = cap.grab(rect)
                    if cap.notice:
                        self.on_status(cap.notice)
                        cap.notice = ""
                    self._apply_mask(frame, rect)
                    res = engine.process(frame, t0, debug=self.debug, locked=lock_on)
                    self.last_result = res
                    self._emit(res, rect, state, sampler, engine, src, t0, lock_on)
                    failures = 0
                except Exception as e:  # noqa: BLE001 - keep scanning: a grab can fail (lock screen,
                    # UAC prompt, display change) and one bad frame mustn't end it for good
                    failures += 1
                    if failures <= 3 or failures % 50 == 0:
                        log.exception("scan failed (%d in a row)", failures)
                    if failures == 1:
                        self.on_status(f"scan failed ({type(e).__name__}); retrying")
                        last_desc = ""  # say what's being scanned again once it works
                    if failures % 3 == 0:  # e.g. the monitors changed under the screen grabber
                        cap.close()
                        cap = Capturer(cfg.capture.method)
                    self._stop.wait(min(5.0, 0.5 * failures))
                    continue
                interval = cfg.capture.locked_interval_s if lock_on else cfg.capture.interval_s
                dt = interval - (time.monotonic() - t0)
                if dt > 0:
                    self._stop.wait(dt)
        except Exception:  # noqa: BLE001
            log.exception("pipeline crashed")
            self.on_status("pipeline crashed - see log")
        finally:
            cap.close()

    def _reload_ocr(self, engine: SubtitleEngine, threads: int) -> int:
        """Rebuild OCR with the thread count the translator now calls for (about 1 s without scans).
        The engine keeps what it has learnt about the screen. Returns the thread count in use."""
        want = ocr_threads(self.cfg)
        try:
            engine.ocr = make_ocr(self.cfg, want)
        except Exception:  # noqa: BLE001 - keep the OCR that works
            log.exception("could not reload OCR with %d threads", want)
            return want  # don't retry every scan; the old OCR keeps running
        log.info("OCR reloaded with %s threads", want or "default")
        return want

    def _clear_all(self, state: CaptionSlots) -> None:
        for slot in state.clear_all():
            self.on_subtitle("", "clear", None, slot)

    def _apply_mask(self, frame: np.ndarray, rect: Rect) -> None:
        l, t, w, h = rect
        for ml, mt, mw, mh in self._mask_rects:
            x0, y0 = max(0, ml - l), max(0, mt - t)
            x1, y1 = min(w, ml + mw - l), min(h, mt + mh - t)
            if x1 > x0 and y1 > y0:
                frame[y0:y1, x0:x1] = 0

    def _emit(self, res: FrameResult, rect: Rect, state: CaptionSlots, sampler: LockSampler,
              engine: SubtitleEngine, src: Rect | None, t: float, locked: bool) -> None:
        l, top = rect[0], rect[1]
        picks = res.picks
        for slot, text, r in state.update([(p.text, p.rect, p.conf) for p in picks], t):
            if text:
                lh = next((p.line_height for p in picks if p.rect == r), 0.0)
                self.on_subtitle(text, "new", (r[0] + l, r[1] + top, r[2] + l, r[3] + top, lh), slot)
            else:
                self.on_subtitle("", "clear", None, slot)
        if res.ocr_ran and self.on_prefetch is not None:
            if res.pending_text:
                self.on_prefetch(res.pending_text)  # seen once, confirmation comes next tick
            for text in state.pending():
                self.on_prefetch(text)  # waiting for stability_frames
        if res.ocr_ran and res.pick and not locked:
            x0, y0, x1, y1 = res.pick.rect
            sampler.add((x0 + l, y0 + top, x1 + l, y1 + top), res.pick.line_height)
        if self.debug and res.ocr_ran:
            boxes = [DebugBox(rect=(int(b.x0) + l, int(b.y0) + top, int(b.x1) + l, int(b.y1) + top),
                              text=b.text or "", score=b.score, kind=_kind(b.flags)) for b in res.boxes]
            vr = res.video_rect
            snap = DebugSnapshot(
                capture_rect=rect, boxes=boxes,
                video_rect=(vr[0] + l, vr[1] + top, vr[2] + l, vr[3] + top) if vr and not locked else None,
                lock_preview=None if locked else sampler.compute(self._screen_video(engine, rect), self._bounds(src)),
                locked=locked, timings=dict(res.timings), ocr_ran=res.ocr_ran)
            self.on_debug(snap)

    @staticmethod
    def _screen_video(engine: SubtitleEngine, rect: Rect):
        vr = engine.diff.video_rect()
        if vr is None:
            return None
        return vr[0] + rect[0], vr[1] + rect[1], vr[2] + rect[0], vr[3] + rect[1]

    @staticmethod
    def _bounds(src: Rect | None):
        if src is None:
            return None
        return src[0], src[1], src[0] + src[2], src[1] + src[3]

    def _handle_commands(self, engine: SubtitleEngine, cap: Capturer, sampler: LockSampler,
                         state: CaptionSlots) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            cfg = self.cfg
            if cmd == "clear":
                self._clear_all(state)
            elif cmd == "reset":
                engine.reset()
                sampler.clear()
            elif cmd == "unlock":
                cfg.set("lock.locked_rect", None)
                cfg.set("lock.locked_relative_to_window", False)
                cfg.save_state()
                engine.reset()
                self.on_status("unlocked: scanning the whole source again")
            elif cmd == "lock":
                if self.locked:
                    self.on_status("already locked (unlock first to re-lock)")
                    continue
                src, _ = cap.source_rect(cfg.capture)
                if src is None:
                    self.on_status("can't lock: capture source not available")
                    continue
                last = self.last_result
                video = None
                if last is not None and last.video_rect is not None:
                    video = (last.video_rect[0] + src[0], last.video_rect[1] + src[1],
                             last.video_rect[2] + src[0], last.video_rect[3] + src[1])
                r = sampler.compute(video, self._bounds(src))
                if r is None:
                    self.on_status(f"can't lock yet: need {cfg.lock.min_samples} subtitle sightings "
                                   f"(have {len(sampler.rects)}) - let it run while subtitles show")
                    continue
                rel = cfg.capture.source == "window"
                stored = [r[0] - src[0], r[1] - src[1], r[2], r[3]] if rel else list(r)
                cfg.set("lock.locked_rect", stored)
                cfg.set("lock.locked_relative_to_window", rel)
                cfg.save_state()
                engine.reset()
                self.on_status(f"locked to {r[2]}x{r[3]} at ({r[0]}, {r[1]})")
