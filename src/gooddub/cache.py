"""Content-hash stage cache and translation memory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from .store import AtomicJsonStore


def canonical_hash(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            digest.update(b"b:")
            digest.update(part)
            continue
        if isinstance(part, Path):
            value = str(part)
        elif isinstance(part, (dict, list, tuple, int, float, bool)) or part is None:
            value = json.dumps(part, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            value = str(part)
        digest.update(b"j:")
        digest.update(value.encode("utf-8"))
    return digest.hexdigest()


def content_hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StageCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, stage: str, payload: Any, settings: Any) -> str:
        return canonical_hash(stage, payload, settings)

    def path_for(self, stage: str, payload: Any, settings: Any) -> Path:
        return self.root / f"{stage}_{self.key(stage, payload, settings)[:24]}.json"

    def get_or_compute(self, stage: str, payload: Any, settings: Any, producer: Callable[[], Any]) -> Any:
        path = self.path_for(stage, payload, settings)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        value = producer()
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        temp = path.with_suffix(".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
        return value


class TranslationMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.store = AtomicJsonStore(self.path.parent)
        self.name = self.path.name

    @staticmethod
    def make_key(text: str, context_hash: str, glossary_hash: str) -> str:
        return canonical_hash(text, context_hash, glossary_hash)

    def get(self, text: str, context_hash: str, glossary_hash: str) -> str | None:
        data = self.store.read(self.name, {})
        return data.get(self.make_key(text, context_hash, glossary_hash))

    def put(self, text: str, context_hash: str, glossary_hash: str, translation: str) -> None:
        data = dict(self.store.read(self.name, {}))
        data[self.make_key(text, context_hash, glossary_hash)] = translation
        self.store.write(self.name, data)
