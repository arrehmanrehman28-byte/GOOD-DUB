"""Theme loading for the Studio UI (kept importable without side effects)."""

from pathlib import Path

_THEME_PATH = Path(__file__).resolve().parent / "theme.css"
THEME_CSS = _THEME_PATH.read_text(encoding="utf-8")
