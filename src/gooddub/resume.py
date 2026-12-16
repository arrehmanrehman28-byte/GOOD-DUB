"""Resume planning: decide, from persisted state alone, what a new session must do."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def resume_plan(project: dict[str, Any], root: str | Path) -> dict[str, Any]:
    """Classify every line as completed / missing / pending.

    A line counts as completed only when a take is selected AND its file exists under the
    project root. A selected take whose file was lost (torn Drive sync, manual delete) is
    `missing` and will be re-synthesized deterministically — never assumed done.
    """
    base = Path(root)
    completed: list[int] = []
    missing: list[int] = []
    pending: list[int] = []
    for line in project.get("lines", []):
        line_id = int(line["id"])
        selected = line.get("selectedTake")
        take_file = None
        if selected is not None:
            for take in line.get("takes", []):
                if str(take.get("id")) == str(selected):
                    take_file = take.get("file")
                    break
        if selected is None or take_file is None:
            pending.append(line_id)
        elif (base / str(take_file)).exists():
            completed.append(line_id)
        else:
            missing.append(line_id)
    return {
        "completed": completed,
        "missing": missing,
        "pending": pending,
        "linesToSynthesize": missing + pending,
    }
