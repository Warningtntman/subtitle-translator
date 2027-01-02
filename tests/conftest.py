"""Windows made by the tests are laid out and drawn as always, but never put on the screen."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True, scope="session")
def nothing_on_the_screen():
    from PySide6.QtCore import Qt

    from subtrans.ui import control_window, debug_overlay, overlay, region_select, settings_dialog

    def keep_off(cls):
        init = cls.__init__

        def wrapped(self, *a, **k):
            init(self, *a, **k)
            self.setAttribute(Qt.WA_DontShowOnScreen)

        cls.__init__ = wrapped

    for cls in (control_window.ControlWindow, overlay.SubtitleOverlay, debug_overlay.DebugOverlay,
                region_select.RegionSelector, settings_dialog.SettingsDialog):
        keep_off(cls)
