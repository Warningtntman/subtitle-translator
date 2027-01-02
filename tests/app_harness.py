"""app.Controller for tests: the real class (it is nested in run_gui), without a pipeline thread,
hotkeys, a translator that goes online, or a state file."""
from __future__ import annotations

import ast
import textwrap
import time
from pathlib import Path

import subtrans.app as app_module


def make_controller(cfg, tmp_path: Path, translator=None, in_tray: bool = False):
    """translator: used instead of create_translator(cfg.translate)."""
    from PySide6.QtGui import QIcon, QPixmap
    from PySide6.QtWidgets import QApplication

    from subtrans.pipeline import Pipeline

    class StillPipeline(Pipeline):
        def start(self) -> None:
            pass

        def stop(self, timeout: float = 3.0) -> None:
            pass

    class NoHotkeys:
        failed: list = []

        def __init__(self, *a) -> None:
            pass

        start = wait_ready = stop = lambda self: None

    src = Path(app_module.__file__).read_text(encoding="utf-8")
    run_gui = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "run_gui")
    cls = next(n for n in run_gui.body if isinstance(n, ast.ClassDef) and n.name == "Controller")
    code = "\n" * (cls.lineno - 1) + textwrap.dedent(" " * cls.col_offset + ast.get_source_segment(src, cls))
    ns = dict(vars(app_module))
    imports = [n for n in run_gui.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=imports, type_ignores=[]), app_module.__file__, "exec"), ns)
    ns.update(cfg=cfg, app=QApplication.instance() or QApplication([]), start_in_tray=in_tray,
              Pipeline=StillPipeline, HotkeyThread=NoHotkeys, ROOT=tmp_path,
              make_icon=lambda active: QIcon(QPixmap(16, 16)))
    if translator is not None:
        ns["create_translator"] = lambda cfg: translator
    cfg._state_path = None
    exec(compile(code, app_module.__file__, "exec"), ns)
    return ns["Controller"]()


def close_controller(ctl) -> None:
    if ctl._settings is not None:
        ctl._settings.reject()
    ctl.window._quitting = True
    ctl.service.close()
    for w in (*ctl.overlays(), ctl.note, ctl.window, ctl.tray, ctl.debug_view):
        w.hide()
    for timer in (ctl._mask_timer, ctl._version_timer, ctl._save_timer):
        timer.stop()


def pump(seconds: float = 0.05) -> None:
    """Let Qt deliver queued signals."""
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.instance().processEvents()
        time.sleep(0.005)
