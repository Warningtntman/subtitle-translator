"""Small ctypes layer over the Win32 calls we need (no pywin32 dependency)."""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from ctypes import wintypes

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
WDA_NONE = 0x0
WDA_EXCLUDEFROMCAPTURE = 0x11
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), ctypes.c_void_p, wintypes.LPARAM]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD


def set_dpi_aware() -> None:
    """Per-monitor DPI awareness so screen coordinates are physical pixels.
    Qt does this itself; call it only in headless (no-Qt) runs."""
    if not IS_WINDOWS:
        return
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


def monitor_corners() -> list[tuple[int, int]]:
    """(left, top) of each monitor in physical pixels, in the order Windows lists them, which is how
    the screen grabber numbers them (from 1)."""
    if not IS_WINDOWS:
        return []
    out: list[tuple[int, int]] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
                               wintypes.LPARAM)

    def cb(_monitor, _dc, rect, _lparam):
        out.append((rect.contents.left, rect.contents.top))
        return True

    user32.EnumDisplayMonitors(None, None, proto(cb), 0)
    return out


def set_click_through(hwnd: int, enabled: bool) -> None:
    if not IS_WINDOWS:
        return
    style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    flags = WS_EX_TRANSPARENT | WS_EX_LAYERED
    style = (style | flags | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW) if enabled else (style & ~WS_EX_TRANSPARENT) | WS_EX_TOOLWINDOW
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)


def exclude_from_capture(hwnd: int) -> bool:
    """Hide a window from screen capture (Windows 10 2004+). Returns success."""
    if not IS_WINDOWS:
        return False
    ok = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    if not ok:
        log.warning("SetWindowDisplayAffinity failed (error %d); overlay will be masked instead", ctypes.get_last_error())
    return ok


def _title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _cloaked(hwnd: int) -> bool:
    val = wintypes.DWORD()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(val), ctypes.sizeof(val)) != 0:
        return False
    return val.value != 0


def _is_ours(hwnd: int) -> bool:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value == os.getpid()


def list_windows() -> list[tuple[int, str]]:
    """Visible top-level windows of other programs, with a title: [(hwnd, title)]."""
    if not IS_WINDOWS:
        return []
    out: list[tuple[int, str]] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd) and not _cloaked(hwnd):
            ex = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            title = _title(hwnd)
            if title and not ex & WS_EX_TOOLWINDOW and not _is_ours(hwnd):
                out.append((int(hwnd), title))
        return True

    user32.EnumWindows(proto(cb), 0)
    return out


def find_window(title_substring: str, exact: bool = False) -> int | None:
    """A visible window by its title. ``exact``: only one with just this title."""
    needle = title_substring.lower()
    wins = list_windows()
    # exactly this title first: "Bilibili" was picked, and "Bilibili - Notepad" may be further in front
    for hwnd, title in wins:
        if needle == title.lower():
            return hwnd
    if exact:
        return None
    for hwnd, title in wins:
        if needle in title.lower():
            return hwnd
    # The title changes with the page (another video or tab), so a title saved last time may be
    # gone: take the same program's window instead ("... - Google Chrome"), if there is just one.
    if " - " in title_substring:
        program = title_substring.rsplit(" - ", 1)[1].strip().lower()
        same = [hwnd for hwnd, title in wins if program and title.lower().endswith(program)]
        if len(same) == 1:
            return same[0]
    return None


def is_window(hwnd: int) -> bool:
    """The window still exists (it may be minimised)."""
    return bool(IS_WINDOWS and user32.IsWindow(hwnd))


def is_minimised(hwnd: int) -> bool:
    return bool(IS_WINDOWS and user32.IsIconic(hwnd))


def to_traditional(text: str) -> str:
    """Simplified Chinese characters replaced by their Traditional forms, as far as Windows knows them."""
    if not IS_WINDOWS or not text:
        return text
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    buf = ctypes.create_unicode_buffer(2 * len(text) + 1)
    n = k32.LCMapStringEx("zh-CN", 0x04000000, text, len(text), buf, len(buf), None, None, 0)  # LCMAP_TRADITIONAL_CHINESE
    return buf[:n] if n else text


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """(left, top, width, height) in physical pixels, without the invisible resize border. None if it
    can't be seen: minimised, hidden (closed to the tray) or on another virtual desktop. Windows still
    has a rectangle for those, with something else on screen there."""
    if not IS_WINDOWS or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    if not user32.IsWindowVisible(hwnd) or _cloaked(hwnd):
        return None
    r = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
    w, h = r.right - r.left, r.bottom - r.top
    if w <= 0 or h <= 0:
        return None
    return r.left, r.top, w, h
