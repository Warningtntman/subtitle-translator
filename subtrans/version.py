"""Program version. Bumped with every change (see CHANGELOG.md):
MAJOR.MINOR.PATCH - minor for new features, patch for fixes.

The running app compares this with the copy on disk and says when a newer version
is waiting for a restart, so keep VERSION a plain string literal on its own line.
"""
from __future__ import annotations

import re
from pathlib import Path

VERSION = "1.11.0"

_RE = re.compile(r'^VERSION\s*=\s*"([^"]+)"', re.M)


def version_on_disk() -> str | None:
    """VERSION as currently written in this file (None if it can't be read)."""
    try:
        m = _RE.search(Path(__file__).read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None
