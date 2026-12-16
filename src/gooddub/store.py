"""Atomic JSON project store, Drive layout, and per-line checkpoint helpers.

Laws enforced here:
- atomic writes: tmp -> fsync -> .bak -> rename (a kill mid-write never loses the last good state),
- corrupt project.json recovers from .bak before failing,
- model weights are refused at every store path (weights live in the HF cache, never on Drive),
- orphan takes are moved to logs/orphans/, never deleted (destructive edits need a snapshot).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

WEIGHT_SUFFIXES = frozenset({".pt", ".pth", ".gguf", ".safetensors", ".bin", ".onnx"})


class WeightsOnDriveError(ValueError):
    """Raised when an attempt is made to store model weights in the project store."""


def assert_not_weights(path: str | Path) -> None:
    suffix = Path(path).suffix.lower()
    if suffix in WEIGHT_SUFFIXES:
        raise WeightsOnDriveError(
            f"refusing to store '{path}': model weights never live on Drive; they belong to the "
            "local HF cache (gooddub.config.PINNED_WEIGHTS verifies them there)"
        )


class AtomicJsonStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def read(self, name: str, default: Any = None) -> Any:
        path = self.path(name)
        backup = path.with_suffix(path.suffix + ".bak")
        if not path.exists():
            if backup.exists():
                return json.loads(backup.read_text(encoding="utf-8"))
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # Survive-kill: a torn write can leave the live file corrupt; the .bak from the
            # previous atomic write is the last known-good state.
            if backup.exists():
                try:
                    return json.loads(backup.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            raise RuntimeError(f"corrupt project file {path} and its .bak are both unreadable") from None

    def write(self, name: str, data: Any) -> Path:
        path = self.path(name)
        assert_not_weights(path)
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


class DriveLayout:
    """The doctrine layout: MyDrive/GoodDub/projects/<id>/{project.json,src/,refs/,takes/,out/,logs/}.

    In Colab the root is a mounted Drive path; in tests it is any local directory. The layout
    is identical in both, so nothing about the session logic knows where it runs.
    """

    SUBDIRS = ("src", "refs", "takes", "out", "logs")

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def dir(self, name: str) -> Path:
        if name not in self.SUBDIRS:
            raise ValueError(f"unknown layout dir '{name}'; expected one of {self.SUBDIRS}")
        return self.root / name

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.SUBDIRS:
            self.dir(name).mkdir(parents=True, exist_ok=True)

    def assert_not_weights(self, path: str | Path) -> None:
        assert_not_weights(path)


def completed_line_ids(project: dict[str, Any]) -> set[int]:
    return {
        int(line["id"])
        for line in project.get("lines", [])
        if line.get("selectedTake") and line.get("locked") is not False
    }


def checkpoint_line(store: AtomicJsonStore, project: dict[str, Any], line: dict[str, Any]) -> dict[str, Any]:
    """Merge one line into the persisted project state and return the updated project.

    The merge reads the DISK state first, not the caller's snapshot: checkpoints accumulate
    across calls, so a kill between checkpoints never loses previously checkpointed lines.
    (An earlier version merged against the in-memory dict, whose lines list stayed empty
    during the loop — every checkpoint silently replaced the whole list with one line.)
    """
    current = store.read("project.json", None)
    base = current if isinstance(current, dict) else project
    lines = [dict(item) for item in base.get("lines", [])]
    for index, existing in enumerate(lines):
        if int(existing.get("id", -1)) == int(line["id"]):
            lines[index] = dict(line)
            break
    else:
        lines.append(dict(line))
    updated = dict(base)
    updated["lines"] = lines
    updated["phases"] = dict(base.get("phases", {}))
    updated["phases"]["synth"] = f"line {line['id']}"
    store.write("project.json", updated)
    return updated


def prune_orphan_takes(project: dict[str, Any], takes_dir: str | Path, orphans_dir: str | Path) -> list[str]:
    """Move take files that project.json does not reference into logs/orphans/.

    Nothing is ever deleted: a wrong prune is reversible by moving files back.
    """
    src = Path(takes_dir)
    dst = Path(orphans_dir)
    if not src.exists():
        return []
    referenced = {Path(take["file"]).name for line in project.get("lines", []) for take in line.get("takes", [])}
    dst.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for path in sorted(src.iterdir()):
        if path.is_file() and path.name not in referenced:
            shutil.move(str(path), str(dst / path.name))
            moved.append(path.name)
    return moved
