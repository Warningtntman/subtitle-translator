"""Capture method selection: dxcam (DXGI) with fallback to mss. Uses a fake dxcam module."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from subtrans import capture
from subtrans.capture import Capturer


class FakeCam:
    def __init__(self, rect, fail=False):
        l, t, r, b = rect
        self._output = types.SimpleNamespace(update_desc=lambda: None, desc=types.SimpleNamespace(
            DesktopCoordinates=types.SimpleNamespace(left=l, top=t, right=r, bottom=b)))
        self.fail = fail
        self.regions = []

    def grab(self, region=None, new_frame_only=True):
        if self.fail:
            raise OSError("DXGI_ERROR_ACCESS_LOST")
        assert region is None  # changing dxcam's region crashes with dxcam 0.3.0
        self.regions.append(region)
        dc = self._output.desc.DesktopCoordinates
        frame = np.full((dc.bottom - dc.top, dc.right - dc.left, 3), 7, np.uint8)
        frame[0, 0] = 9  # marks the display's top-left pixel
        return frame

    def release(self):  # must never be called (crashes with dxcam 0.3.0)
        raise AssertionError("release() called")


@pytest.fixture
def fake_dxcam(monkeypatch):
    outputs = [FakeCam((0, 0, 2256, 1504)), FakeCam((2256, 0, 4176, 1080))]  # primary + a second display

    def create(output_idx=0, output_color="BGR"):
        if output_idx >= len(outputs):
            raise IndexError("no such output")
        return outputs[output_idx]

    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(create=create))
    monkeypatch.setattr(capture, "_DX_CAMERAS", {})
    return outputs


def make(monkeypatch, method="dxcam") -> Capturer:
    cap = Capturer(method)
    monkeypatch.setattr(cap, "_grab_mss", lambda rect: np.zeros((rect[3], rect[2], 3), np.uint8))
    return cap


def test_dxcam_grabs_the_region_relative_to_its_display(fake_dxcam, monkeypatch):
    cap = make(monkeypatch)
    f = cap.grab((100, 200, 300, 50))
    assert f.shape == (50, 300, 3) and f[0, 0, 0] == 7 and f.flags["C_CONTIGUOUS"]  # cut from a dxcam frame
    assert cap.grab((0, 0, 2256, 1504))[0, 0, 0] == 9  # the whole display
    f = cap.grab((2256, 0, 100, 100))  # second display: its own top-left corner
    assert f.shape == (100, 100, 3) and f[0, 0, 0] == 9 and len(fake_dxcam[1].regions) == 1


def test_region_across_two_displays_falls_back_to_mss(fake_dxcam, monkeypatch):
    cap = make(monkeypatch)
    f = cap.grab((2200, 0, 200, 100))
    assert f[0, 0, 0] == 0  # mss


def test_dxcam_that_keeps_failing_is_given_up_with_a_notice(fake_dxcam, monkeypatch):
    fake_dxcam[0].fail = True
    cap = make(monkeypatch)
    for _ in range(Capturer.DX_MAX_ERRORS):
        assert cap.grab((0, 0, 100, 100))[0, 0, 0] == 0  # each failed grab still returns a frame (mss)
    assert cap._dx_disabled and "standard capture" in cap.notice
    fake_dxcam[0].fail = False
    assert cap.grab((0, 0, 100, 100))[0, 0, 0] == 0  # stays on mss


def test_missing_dxcam_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "dxcam", None)  # import raises ImportError
    monkeypatch.setattr(capture, "_DX_CAMERAS", {})
    cap = make(monkeypatch)
    assert cap.grab((0, 0, 64, 64)).shape == (64, 64, 3)
    assert "not installed" in cap.notice


def test_standard_method_never_touches_dxcam(fake_dxcam, monkeypatch):
    cap = make(monkeypatch, method="mss")
    assert cap.grab((0, 0, 10, 10))[0, 0, 0] == 0 and fake_dxcam[0].regions == []


def test_dxcam_keeps_working_after_the_resolution_goes_up(fake_dxcam, monkeypatch):
    """The display's rectangle was remembered from the first grab: after a change to a higher
    resolution the screen never fitted it again, and every grab silently used the slow method."""
    cap = make(monkeypatch)
    dc = fake_dxcam[0]._output.desc.DesktopCoordinates
    dc.right, dc.bottom = 1920, 1080
    assert cap.grab((0, 0, 1920, 1080))[0, 0, 0] == 9
    dc.right, dc.bottom = 2256, 1504  # dxcam updates this when the display changes
    f = cap.grab((0, 0, 2256, 1504))
    assert f.shape == (1504, 2256, 3) and f[0, 0, 0] == 9


def test_dxcam_notices_a_higher_resolution_without_a_grab_in_between(fake_dxcam, monkeypatch):
    """dxcam reads the display's rectangle again only when a grab goes wrong. Paused during the change,
    the first area to grab didn't fit the old rectangle, so dxcam was never asked again."""
    cap = make(monkeypatch)
    out = fake_dxcam[0]._output
    dc = out.desc.DesktopCoordinates
    dc.right, dc.bottom = 1920, 1080
    assert cap.grab((0, 0, 1920, 1080))[0, 0, 0] == 9
    out.update_desc = lambda: (setattr(dc, "right", 2256), setattr(dc, "bottom", 1504))
    f = cap.grab((0, 0, 2256, 1504))
    assert f.shape == (1504, 2256, 3) and f[0, 0, 0] == 9


def test_a_dxcam_frame_smaller_than_the_area_is_not_used(fake_dxcam, monkeypatch):
    """A frame from before a display change would come out cut short."""
    cap = make(monkeypatch)
    monkeypatch.setattr(fake_dxcam[0], "grab", lambda **k: np.full((600, 800, 3), 7, np.uint8))
    f = cap.grab((100, 500, 1000, 400))
    assert f.shape == (400, 1000, 3) and f[0, 0, 0] == 0  # mss


def test_a_frame_grabbed_while_the_displays_change_places_is_not_used(fake_dxcam, monkeypatch):
    """dxcam finds that out during the grab: the frame then shows another place than the one asked for."""
    cap = make(monkeypatch)
    cam, dc = fake_dxcam[0], fake_dxcam[0]._output.desc.DesktopCoordinates
    grab = cam.grab

    def moved_meanwhile(**k):
        dc.left, dc.right = 1920, 1920 + 2256
        return grab(**k)

    monkeypatch.setattr(cam, "grab", moved_meanwhile)
    assert cap.grab((0, 0, 300, 200))[0, 0, 0] == 0  # mss
