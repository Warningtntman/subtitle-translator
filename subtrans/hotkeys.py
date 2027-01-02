"""Global hotkeys via Win32 RegisterHotKey (no admin rights, no keyboard hook).

RegisterHotKey delivers WM_HOTKEY to the message queue of the thread that
registered it, so registration and the GetMessage loop live on one thread.
"""
from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes
from typing import Callable

from . import win32

log = logging.getLogger(__name__)

MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT = 0x4000
SPECIAL_VK = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "pause": 0x13, "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD, ";": 0xBA, "'": 0xDE,
    ",": 0xBC, ".": 0xBE, "/": 0xBF, "\\": 0xDC,
}


def parse_hotkey(spec: str) -> tuple[int, int]:
    """'ctrl+alt+p' -> (modifiers, virtual-key code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"empty hotkey {spec!r}")
    mods = 0
    for p in parts[:-1]:
        if p not in MODS:
            raise ValueError(f"unknown modifier {p!r} in {spec!r}")
        mods |= MODS[p]
    key = parts[-1]
    if len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    elif key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        vk = 0x70 + int(key[1:]) - 1
    elif key in SPECIAL_VK:
        vk = SPECIAL_VK[key]
    else:
        raise ValueError(f"unknown key {key!r} in {spec!r}")
    return mods, vk


def key_name(spec: str) -> str:
    """'ctrl+alt+p' -> 'Ctrl+Alt+P', for messages and tooltips."""
    return "+".join(p.strip().capitalize() for p in spec.split("+") if p.strip())


ACTIONS = {"toggle_run": "pause", "toggle_debug": "show all text", "lock_region": "lock", "unlock_region": "unlock",
           "toggle_overlay": "overlay", "move_overlay": "move overlay", "quit": "quit"}


def failed_text(failed: list[tuple[str, str, str]]) -> str:
    """HotkeyThread.failed in words for the user, or ""."""
    if not failed:
        return ""
    return "Hotkeys that don't work: " + "; ".join(
        f"{key_name(spec) or 'none'} ({ACTIONS.get(name, name)}): {why}" for name, spec, why in failed
    ) + ". You can choose other keys in config.yaml."


class HotkeyThread(threading.Thread):
    def __init__(self, bindings: dict[str, str], callback: Callable[[str], None]) -> None:
        super().__init__(name="hotkeys", daemon=True)
        self.bindings = bindings
        self.callback = callback
        self.failed: list[tuple[str, str, str]] = []  # (action, keys, why) of each that won't work
        self._tid: int | None = None
        self._ready = threading.Event()

    def run(self) -> None:
        if not win32.IS_WINDOWS:
            self._ready.set()
            return
        u = win32.user32
        self._tid = win32.kernel32.GetCurrentThreadId()
        names: dict[int, str] = {}
        taken: dict[tuple[int, int], str] = {}  # by another of our own
        for i, (name, spec) in enumerate(self.bindings.items(), start=1):
            try:
                mods, vk = parse_hotkey(spec)
            except ValueError as e:
                log.warning("hotkey %s: %s", name, e)
                self.failed.append((name, spec, str(e).removesuffix(f" in {spec!r}")))
                continue
            if (mods, vk) in taken:
                log.warning("hotkey %s (%s) is also set for %s", name, spec, taken[mods, vk])
                self.failed.append((name, spec, f"also set for {ACTIONS.get(taken[mods, vk], taken[mods, vk])}"))
                continue
            taken[mods, vk] = name
            if u.RegisterHotKey(None, i, mods | MOD_NOREPEAT, vk):
                names[i] = name
            else:
                log.warning("hotkey %s (%s) is already used by another program", name, spec)
                self.failed.append((name, spec, "used by another program"))
        self._ready.set()
        msg = wintypes.MSG()
        try:
            while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == win32.WM_HOTKEY and msg.wParam in names:
                    try:
                        self.callback(names[msg.wParam])
                    except Exception:  # noqa: BLE001
                        log.exception("hotkey handler failed")
        finally:
            for i in names:
                u.UnregisterHotKey(None, i)

    def wait_ready(self, timeout: float = 2.0) -> None:
        self._ready.wait(timeout)

    def stop(self) -> None:
        if self._tid is not None and win32.IS_WINDOWS:
            win32.user32.PostThreadMessageW(self._tid, win32.WM_QUIT, 0, 0)
