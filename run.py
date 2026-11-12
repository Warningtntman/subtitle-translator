"""Start the subtitle translator.

Double-click "Start Subtitle Translator.bat" (or the desktop / Start menu shortcut), or run
    .venv\\Scripts\\python.exe run.py
Plain `python run.py` also works: if that Python lacks the packages, this hands over to .venv.
"""
import importlib.util
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = ("rapidocr", "PySide6", "rapidfuzz", "mss", "onnxruntime")


def _fatal(msg: str) -> None:
    log = ROOT / "startup_error.log"
    try:
        log.write_text(msg, encoding="utf-8")
    except OSError:
        pass
    if sys.stderr is not None:
        print(msg, file=sys.stderr)
    else:  # started without a console (shortcut / pythonw): a message box is the only way to say it
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, msg[-1800:] + f"\n\n(Also saved to {log})",
                                         "Subtitle Translator could not start", 0x10)


def _hand_over_to_venv() -> None:
    """If this interpreter is missing the packages but the project's .venv exists, run there."""
    if all(importlib.util.find_spec(m) is not None for m in NEEDED):
        return
    exe = "pythonw.exe" if Path(sys.executable).name.lower() == "pythonw.exe" else "python.exe"
    venv_py = ROOT / ".venv" / "Scripts" / exe
    if venv_py.exists() and Path(sys.executable).resolve() != venv_py.resolve():
        sys.exit(subprocess.call([str(venv_py), str(ROOT / "run.py"), *sys.argv[1:]]))


if __name__ == "__main__":
    _hand_over_to_venv()
    try:
        from subtrans.app import main

        sys.exit(main())
    except SystemExit:
        raise
    except ModuleNotFoundError as e:
        _fatal(f"A required package is missing ({e.name}).\n\n"
               "Set up the project's Python environment first (see README.md, Setup):\n"
               "  python -m venv .venv\n"
               "  .venv\\Scripts\\python.exe -m pip install -r requirements.txt\n\n" + traceback.format_exc())
        sys.exit(1)
    except Exception:  # noqa: BLE001
        _fatal(traceback.format_exc())
        sys.exit(1)
