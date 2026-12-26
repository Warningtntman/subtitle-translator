"""Screen capture with mss: whole monitor, a chosen window, or a dragged region,
optionally narrowed to the locked subtitle band. All rects are physical pixels,
(left, top, width, height)."""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from . import win32
from .config import CaptureCfg, LockCfg

log = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]


# dxcam cameras are process-wide singletons (one per display output). They are never released and
# their capture region is never changed: in dxcam 0.3.0 both free a DXGI object explicitly and
# then let comtypes free it a second time, which crashes the process with an access violation.
# Left alone, comtypes frees them once when the process exits.
_DX_CAMERAS: dict[int, object] = {}  # output index -> camera


class Capturer:
    """Owns an mss instance (and uses dxcam when ``method`` is "dxcam"). mss handles are
    thread-bound: create and use in one thread."""

    DX_MAX_ERRORS = 3
    LOCK_MIN_LEFT = 0.7  # share of a locked band's width and height that has to be inside the source
    MONITOR_REFRESH_S = 10.0  # mss reads the monitor layout once: look again this often

    def __init__(self, method: str = "mss") -> None:
        import mss

        self._sct = mss.MSS()
        self._sct_t = time.monotonic()
        self.window: tuple[int | None, str] = (None, "")  # captured window: handle, title it was picked by
        self.method = method
        self._dx_disabled = ""  # why dxcam was given up on ("" = still usable)
        self._dx_errors = 0
        self.notice = ""  # a message for the user (set once when dxcam can't be used)

    @property
    def monitors(self) -> list[dict]:
        return self._fresh_monitors()

    def _fresh_monitors(self) -> list[dict]:
        """The monitor layout, read again every few seconds (a resolution change or a monitor
        plugged in or out while running)."""
        now = time.monotonic()
        if now - self._sct_t >= self.MONITOR_REFRESH_S:
            self._sct_t = now
            try:
                import mss

                old, self._sct = self._sct, mss.MSS()
                old.close()
            except Exception as e:  # noqa: BLE001 - keep the old layout
                log.warning("could not re-read the monitor layout: %s", e)
        return self._sct.monitors

    def monitor_rect(self, index: int) -> Rect:
        mons = self._fresh_monitors()
        m = mons[index] if 0 <= index < len(mons) else mons[1]
        return m["left"], m["top"], m["width"], m["height"]

    def source_rect(self, cfg: CaptureCfg) -> tuple[Rect | None, str]:
        """Rect of the configured capture source, plus a short description."""
        if cfg.source == "window" and cfg.window_title:
            # Keep the window once found: its title changes with the page (the next video), so it is
            # only looked up by title again when that window is gone.
            hwnd, title = self.window
            if hwnd is None or title != cfg.window_title or not win32.is_window(hwnd):
                hwnd = win32.find_window(cfg.window_title)
                self.window = (hwnd, cfg.window_title)
            if hwnd is not None:
                r = win32.window_rect(hwnd)
                if r is None and not win32.is_minimised(hwnd):
                    # Hidden: closed to the tray, say, and perhaps opened again in a new window.
                    again = win32.find_window(cfg.window_title, exact=True)
                    if again is not None:
                        self.window = (again, cfg.window_title)
                        r = win32.window_rect(again)
                if r is not None:
                    return r, f"window '{cfg.window_title}'"
                return None, f"window '{cfg.window_title}' is hidden or minimised"
            return None, f"window '{cfg.window_title}' not found"
        if cfg.source == "region" and cfg.region and len(cfg.region) == 4:
            return tuple(int(v) for v in cfg.region), "region"
        return self.monitor_rect(cfg.monitor), f"monitor {cfg.monitor}"

    def capture_rect(self, cfg: CaptureCfg, lock: LockCfg,
                     locked: bool) -> tuple[Rect | None, Rect | None, str, bool]:
        """(rect to grab, rect of the unlocked source, description, whether the lock applies).
        A locked band that no longer fits the source (window resized, monitor gone) doesn't apply:
        the whole source is scanned the normal way until it fits again or is unlocked."""
        src, desc = self.source_rect(cfg)
        if src is None:
            return None, None, desc, False
        if locked and lock.locked_rect:
            l, t, w, h = lock.locked_rect
            if lock.locked_relative_to_window and cfg.source == "window":
                l, t = l + src[0], t + src[1]
            r = clip_rect((l, t, w, h), src if cfg.source == "window" else self._virtual_screen())
            # a sliver of the band has no room for a line of text
            if r is not None and r[2] >= self.LOCK_MIN_LEFT * w and r[3] >= self.LOCK_MIN_LEFT * h:
                return r, src, desc + " (locked)", True
            return src, src, desc + " (the locked band is outside it: scanning all of it; unlock to re-lock)", False
        return src, src, desc, False

    def _virtual_screen(self) -> Rect:
        m = self._fresh_monitors()[0]
        return m["left"], m["top"], m["width"], m["height"]

    def grab(self, rect: Rect) -> np.ndarray:
        if self.method == "dxcam" and not self._dx_disabled:
            frame = self._grab_dx(rect)
            if frame is not None:
                return frame
        return self._grab_mss(rect)

    # ------------------------------------------------------------- dxcam
    def _dx_camera_for(self, rect: Rect):
        """(camera, desktop rect of its output) for the output that fully contains ``rect``."""
        found = self._dx_output(rect)
        if found[0] is None and _DX_CAMERAS:
            # dxcam reads an output's place and size again only when a grab goes wrong. Do it here, or an
            # area that fits only since a change of resolution is never grabbed with it.
            for cam in _DX_CAMERAS.values():
                cam._output.update_desc()
            found = self._dx_output(rect)
        return found

    def _dx_output(self, rect: Rect):
        import dxcam

        l, t, w, h = rect
        idx = 0
        while True:
            if idx not in _DX_CAMERAS:
                try:
                    cam = dxcam.create(output_idx=idx, output_color="BGR")
                except Exception:  # noqa: BLE001 - no output with this index
                    return None, None
                _DX_CAMERAS[idx] = cam
            cam = _DX_CAMERAS[idx]
            # Read each time, it changes with the resolution and the monitor layout. A remembered one
            # kept the whole screen from ever fitting again after going up in resolution, and every
            # grab went to the slow method without a word.
            dc = cam._output.desc.DesktopCoordinates
            ol, ot, orr, ob = dc.left, dc.top, dc.right, dc.bottom
            if ol <= l and ot <= t and l + w <= orr and t + h <= ob:
                return cam, (ol, ot, orr, ob)
            idx += 1
            if idx > 8:
                return None, None

    def _grab_dx(self, rect: Rect) -> np.ndarray | None:
        """A frame via DXGI desktop duplication, or None to use mss for this grab (rect spans
        several displays, nothing captured yet for a new region, or an error)."""
        try:
            cam, out = self._dx_camera_for(rect)
            if cam is None:
                return None
            l, t, w, h = rect
            # Always grab the whole display and cut the area out here: changing dxcam's capture
            # region rebuilds its staging surface, which hits the same double release and crashes.
            # new_frame_only=False: an unchanged screen gives back the last frame.
            full = cam.grab(new_frame_only=False)
            dc = cam._output.desc.DesktopCoordinates
            if full is None or (dc.left, dc.top, dc.right, dc.bottom) != out:
                return None  # (the displays changed, which dxcam found out during the grab)
            x, y = l - out[0], t - out[1]
            if x == 0 and y == 0 and (h, w) == full.shape[:2]:
                frame = full
            else:
                if y + h > full.shape[0] or x + w > full.shape[1]:
                    return None  # a frame from before the display changed
                frame = np.ascontiguousarray(full[y:y + h, x:x + w])
            self._dx_errors = 0
            return frame
        except ImportError as e:
            self._give_up_dx(f"dxcam is not installed ({e})")
        except Exception as e:  # noqa: BLE001 - e.g. secure desktop, display mode change
            self._dx_errors += 1
            log.warning("dxcam grab failed (%d/%d): %s", self._dx_errors, self.DX_MAX_ERRORS, e)
            if self._dx_errors >= self.DX_MAX_ERRORS:
                self._give_up_dx(f"dxcam kept failing ({e})")
        return None

    def _give_up_dx(self, why: str) -> None:
        self._dx_disabled = why
        self.notice = f"Fast capture unavailable: {why}. Using standard capture."
        log.warning(self.notice)

    # --------------------------------------------------------------- mss
    def _grab_mss(self, rect: Rect) -> np.ndarray:
        l, t, w, h = rect
        shot = self._sct.grab({"left": int(l), "top": int(t), "width": int(w), "height": int(h)})
        # BGRA -> BGR. OpenCV does this in ~2.5 ms for a 2256x1504 screen; slicing off the alpha
        # channel with numpy and making it contiguous took ~20 ms.
        return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:  # noqa: BLE001
            pass


def clip_rect(r: Rect, bounds: Rect) -> Rect | None:
    l, t, w, h = r
    bl, bt, bw, bh = bounds
    x0, y0 = max(l, bl), max(t, bt)
    x1, y1 = min(l + w, bl + bw), min(t + h, bt + bh)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1 - x0, y1 - y0
