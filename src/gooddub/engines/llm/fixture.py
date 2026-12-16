"""Deterministic fixture translator for contract tests and the CPU smoke profile."""

from __future__ import annotations

import json
from typing import Any


class FixtureLLMEngine:
    """Returns canned translations from a fixed table. Never used for real dubs."""

    def __init__(self, table: dict[str, str]) -> None:
        self.name = "fixture-llm"
        self.table = table

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def translate(self, messages: list[dict[str, str]], schema: dict[str, Any], seed: int = 0) -> str:
        payload = json.loads(messages[1]["content"])
        translations = []
        for line in payload["lines"]:
            source = str(line.get("text", ""))
            translation = self.table.get(source)
            if translation is None:
                raise RuntimeError(f"fixture translator has no entry for {source!r}")
            budget = int(line["budgetChars"])
            translation = self._fit(translation, budget)
            translations.append({"id": int(line["id"]), "text": translation, "short": translation})
        return json.dumps({"translations": translations}, ensure_ascii=False)

    @staticmethod
    def _fit(text: str, budget: int) -> str:
        if len(text) <= budget:
            return text
        clipped = text[:budget]
        cut = max(clipped.rfind(" "), 0)
        candidate = clipped[:cut].rstrip() if cut > 0 else clipped.rstrip()
        if not candidate:
            candidate = clipped.rstrip()
        if not candidate.endswith(("।", ".", "!", "?")):
            candidate += "।"
        return candidate[:budget] if len(candidate) > budget else candidate
