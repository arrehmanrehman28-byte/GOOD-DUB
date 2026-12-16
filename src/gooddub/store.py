"""Atomic JSON project store and per-line checkpoint helpers."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


class AtomicJsonStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def read(self, name: str, default: Any = None) -> Any:
        path = self.path(name)
        if not path.exists():
            backup = path.with_suffix(path.suffix + ".bak")
            if backup.exists():
                return json.loads(backup.read_text(encoding="utf-8"))
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"corrupt project file {path}: {exc}") from exc

    def write(self, name: str, data: Any) -> Path:
        path = self.path(name)
        backup = path.with_suffix(path.suffix + ".bak")
        temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        temp.write_text(payload, encoding="utf-8")
        with temp.open("rb") as handle:
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copy2(path, backup)
        os.replace(temp, path)
        return path

    def checkpoint(self, project: dict[str, Any], phase: str, line_id: int | None = None) -> Path:
        phases = dict(project.get("phases", {}))
        phases[phase] = "done" if line_id is None else f"line {line_id}"
        project = dict(project)
        project["phases"] = phases
        return self.write("project.json", project)


def completed_line_ids(project: dict[str, Any]) -> set[int]:
    return {
        int(line["id"])
        for line in project.get("lines", [])
        if line.get("selectedTake") and line.get("locked") is not False
    }


def checkpoint_line(store: AtomicJsonStore, project: dict[str, Any], line: dict[str, Any]) -> Path:
    lines = [dict(item) for item in project.get("lines", [])]
    for index, existing in enumerate(lines):
        if int(existing.get("id", -1)) == int(line["id"]):
            lines[index] = dict(line)
            break
    else:
        lines.append(dict(line))
    updated = dict(project)
    updated["lines"] = lines
    updated["phases"] = dict(project.get("phases", {}))
    updated["phases"]["synth"] = f"line {line['id']}"
    return store.write("project.json", updated)
