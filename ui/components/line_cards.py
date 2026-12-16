"""Line cards: lazy 15-card-per-page rendering with status dots, flags, and filters."""

from __future__ import annotations

from typing import Any

CARDS_PER_PAGE = 15

STATUS_DOTS = {
    "done": "●",
    "locked": "🔒",
    "edited": "✎",
    "queued": "…",
    "flagged": "▲",
    "todo": "○",
}


def _matches(line: dict[str, Any], filter_mode: str) -> bool:
    if filter_mode == "all":
        return True
    if filter_mode == "flagged":
        return bool(line.get("flags"))
    if filter_mode == "approved":
        return bool(line.get("approved"))
    if filter_mode == "pending":
        return line.get("selectedTake") is None
    if filter_mode == "locked":
        return bool(line.get("locked"))
    return True


def render_page(project: dict[str, Any], page: int, filter_mode: str = "all") -> list[dict[str, Any]]:
    lines = sorted(project.get("lines", []), key=lambda item: int(item["id"]))
    selected = [line for line in lines if _matches(line, filter_mode)]
    start = max(0, int(page)) * CARDS_PER_PAGE
    window = selected[start : start + CARDS_PER_PAGE]
    cards = []
    for line in window:
        status = str(line.get("status", "todo"))
        flags = list(line.get("flags", []))
        cards.append(
            {
                "dot": STATUS_DOTS.get(status, "○"),
                "id": int(line["id"]),
                "time": f"{float(line['start']):.2f}–{float(line['end']):.2f}s",
                "status": status,
                "flags": ", ".join(flags) if flags else "—",
                "source": str(line.get("text", ""))[:60],
                "dub": str(line.get("translation", ""))[:60],
                "voice": str(line.get("refMode", "self")),
                "take": str(line.get("selectedTake") or "—"),
            }
        )
    return cards


def page_count(project: dict[str, Any], filter_mode: str = "all") -> int:
    lines = [line for line in project.get("lines", []) if _matches(line, filter_mode)]
    return max(1, -(-len(lines) // CARDS_PER_PAGE))


def find_fixers(flags: list[str], normalized_lookup: dict[str, str]) -> list[str]:
    """Fixer action names for the flags currently on a card."""
    import re

    actions = []
    for flag in flags:
        key = re.sub(r"\d+(?:\.\d+)?s?", "ns", str(flag).lower())
        action = normalized_lookup.get(key)
        if action:
            actions.append(f"{flag} → {action}")
    return actions
